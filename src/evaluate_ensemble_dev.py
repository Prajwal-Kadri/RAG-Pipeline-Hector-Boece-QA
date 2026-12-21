"""Compare independent agentic QA and blinded A/B reranking on fixed dev evidence."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from agentic_ensemble import answer_ensemble
from eval_generation import load_jsonl,validate_run
from evaluate_step4_dev import write_json,write_run
from evidence_repair import RepairBudget,gateway_model
from metrics import exact_match
from sentence_windows import build_sentence_index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions',type=Path,default=Path('data/questions_dev.jsonl'))
    parser.add_argument('--agent-a-run',type=Path,default=Path('runs/relation_repair/dev/relation_repair.jsonl'))
    parser.add_argument('--agent-a-trace',type=Path,default=Path('runs/relation_repair/dev/checkpoint.jsonl'))
    parser.add_argument('--typed-trace',type=Path,default=Path('runs/typed_repair/dev/checkpoint.jsonl'))
    parser.add_argument('--config',type=Path,default=Path('runs/relation_repair/config.json'))
    parser.add_argument('--corpus',type=Path,default=Path('data/corpus.jsonl'))
    parser.add_argument('--out-dir',type=Path,default=Path('runs/agentic_ensemble'))
    parser.add_argument('--embedding-cache-dir',type=Path)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.questions.name!='questions_dev.jsonl':raise ValueError('Ensemble development is dev-only; never tune on test')
    if args.limit is not None and args.limit<1:raise ValueError('--limit must be positive')
    gold,seeds=load_jsonl(args.questions),load_jsonl(args.agent_a_run)
    if validate_run(gold,seeds) or [(r['id'],r['question']) for r in gold]!=[(r['id'],r['question']) for r in seeds]:
        raise ValueError('Agent A differs from the fixed dev questions')
    role_records={r['prediction']['id']:r for r in load_jsonl(args.agent_a_trace)}
    typed_records={r['prediction']['id']:r for r in load_jsonl(args.typed_trace)}
    if any(role_records[r['id']]['prediction']!=r for r in seeds):raise ValueError('Agent A traces/predictions differ')
    if any(typed_records[r['id']]['prediction']['question']!=r['question'] for r in seeds):raise ValueError('Typed evidence differs from dev questions')
    config=json.loads(args.config.read_text())
    config['ensemble']={'max_new_calls':6,'max_seconds':45,'max_agent_searches':1,'working_words':2000,'observed_words':6000,
                        'agent_A':'cached_role_chain','agent_B':'independent_evidence_first',
                        'judge':'blinded_select_only',**config.get('ensemble',{})}
    files=[args.questions,args.agent_a_run,args.agent_a_trace,args.typed_trace,args.config,args.corpus]
    files.extend(Path('src')/n for n in ('agentic_ensemble.py','evaluate_ensemble_dev.py','relation_repair.py','typed_repair.py',
              'repair_contracts.py','evidence_repair.py','sentence_windows.py','answer_assembly.py','context_rerank.py',
              'llm_client.py','evaluate_step4_dev.py','eval_generation.py','metrics.py','run_step3_baselines.py'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    manifest=args.out_dir/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text())!=hashes:raise ValueError('Inputs/code changed; use a fresh --out-dir')
    write_json(manifest,hashes);write_json(args.out_dir/'config.json',config)
    directory=args.out_dir/'dev';directory.mkdir(exist_ok=True)
    checkpoint=directory/'checkpoint.jsonl'
    completed=load_jsonl(checkpoint) if checkpoint.exists() else []
    if [(r['prediction']['id'],r['prediction']['question']) for r in completed]!=[(r['id'],r['question']) for r in seeds[:len(completed)]]:
        raise ValueError('Checkpoint differs from fixed dev order')
    count=min(len(seeds),args.limit or len(seeds))
    pending=seeds[len(completed):count]
    index=build_sentence_index(load_jsonl(args.corpus),config,args.embedding_cache_dir) if pending else None
    for position,row in enumerate(pending,len(completed)+1):
        current_id=row['id']
        def log(record):
            with (args.out_dir/'api_usage.jsonl').open('a') as handle:
                handle.write(json.dumps({'id':current_id,'time':datetime.now(timezone.utc).isoformat(),**record})+'\n')
        budget=RepairBudget(gateway_model(config,log),config['ensemble']['max_new_calls'],config['ensemble']['max_seconds'])
        selected,candidate_B,titles,trace=answer_ensemble(row['question'],row['answers'][0],role_records[current_id]['trace'],
                                                        typed_records[current_id]['trace'],index,config,budget)
        prediction={**row,'answers':[selected],'context_titles':titles}
        agent_b={**row,'answers':[candidate_B],'context_titles':titles}
        record={'prediction':prediction,'agent_B_prediction':agent_b,'trace':trace}
        with checkpoint.open('a') as handle:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        completed.append(record)
        print(f'Ensemble {current_id}: {position}/{len(seeds)}, {trace["model_calls"]} calls, chose {trace["judge"]["selected_agent"]}',flush=True)
    if len(completed)!=len(gold):
        print('Smoke checkpoint saved; resume without --limit for full dev metrics.',flush=True);return
    metrics={'agent_A_role_chain':write_run(directory/'agent_A_role_chain.jsonl',gold,seeds),
             'agent_B_agentic':write_run(directory/'agent_B_agentic.jsonl',gold,[r['agent_B_prediction'] for r in completed]),
             'ensemble_reranked':write_run(directory/'ensemble_reranked.jsonl',gold,[r['prediction'] for r in completed])}
    write_json(args.out_dir/'dev_metrics.json',metrics)
    oracle=[]
    for g,a,r in zip(gold,seeds,completed):
        scores={'A':exact_match(a['answers'][0]['answer_candidate'],g['answers']['text']),
                'B':exact_match(r['agent_B_prediction']['answers'][0]['answer_candidate'],g['answers']['text']),
                'ABSTAIN':exact_match('unanswerable',g['answers']['text'])}
        actual=exact_match(r['prediction']['answers'][0]['answer_candidate'],g['answers']['text'])
        oracle.append({'id':g['id'],'candidate_EM':scores,'oracle_EM':max(scores.values()),
                       'selected_EM':actual,'missed_available_correct_answer':max(scores.values())>actual})
    # Diagnostic only: gold never participates in candidate generation/ranking.
    write_json(args.out_dir/'oracle_diagnostic.json',{'not_a_submitted_run':True,'new_model_calls':0,
               'oracle_includes_abstention':True,'oracle_EM':sum(r['oracle_EM'] for r in oracle)/len(gold),
               'missed_available_correct_answers':sum(r['missed_available_correct_answer'] for r in oracle),'questions':oracle})
    calls=load_jsonl(args.out_dir/'api_usage.jsonl')
    traces=[r['trace'] for r in completed];tools=[s for t in traces for s in t['tools']]
    summary={'questions':len(gold),'new_api_calls':len(calls),'api_failures':sum(not c['ok'] for c in calls),
             'calls_by_stage':dict(Counter(c['stage'] for c in calls)),
             'tokens':{k:sum((c.get('usage') or {}).get(k,0) or 0 for c in calls) for k in ('prompt_tokens','completion_tokens','total_tokens')},
             'judge_selections':dict(Counter(t['judge']['selected_agent'] for t in traces)),
             'executed_searches':sum('linking_proof' in t for t in tools),'blocked_searches':sum('blocked' in t for t in tools),
             'grounding_rejections':sum(bool(t['agent_B_rejections']) for t in traces),
             'mean_additional_seconds':sum(t['elapsed_seconds'] for t in traces)/len(gold),
             'max_additional_seconds':max(t['elapsed_seconds'] for t in traces),
             'max_working_words':max(t['working_words'] for t in traces),'max_observed_words':max(t['observed_words'] for t in traces)}
    write_json(args.out_dir/'execution_summary.json',summary)
    print(json.dumps({k:v['overall']['exact_match'] for k,v in metrics.items()}),flush=True)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
