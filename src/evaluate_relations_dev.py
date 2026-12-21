"""Evaluate role-chain repair on the saved 65% typed-repair predictions, using dev only."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from evidence_repair import RepairBudget, gateway_model
from relation_repair import repair_answer, should_route
from sentence_windows import build_sentence_index


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions',type=Path,default=Path('data/questions_dev.jsonl'))
    parser.add_argument('--seed-run',type=Path,default=Path('runs/typed_repair/dev/evidence_repair.jsonl'))
    parser.add_argument('--seed-checkpoint',type=Path,default=Path('runs/typed_repair/dev/checkpoint.jsonl'))
    parser.add_argument('--config',type=Path,default=Path('runs/typed_repair/config.json'))
    parser.add_argument('--corpus',type=Path,default=Path('data/corpus.jsonl'))
    parser.add_argument('--out-dir',type=Path,default=Path('runs/relation_repair'))
    parser.add_argument('--embedding-cache-dir',type=Path)
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.questions.name!='questions_dev.jsonl':raise ValueError('Role development is dev-only; never tune on test')
    if args.limit is not None and args.limit<1:raise ValueError('--limit must be positive')
    gold,seeds=load_jsonl(args.questions),load_jsonl(args.seed_run)
    if validate_run(gold,seeds) or [(r['id'],r['question']) for r in gold]!=[(r['id'],r['question']) for r in seeds]:
        raise ValueError('Seed run differs from fixed dev questions')
    seed_records={r['prediction']['id']:r for r in load_jsonl(args.seed_checkpoint)}
    if any(seed_records[r['id']]['prediction']!=r for r in seeds):raise ValueError('Seed traces and predictions differ')
    config=json.loads(args.config.read_text())
    config['relation_repair']={'max_model_calls':8,'max_seconds':50,'max_searches':3,'max_reads':3,
                               'working_words':2000,'observed_words':6000,**config.get('relation_repair',{})}
    files=[args.questions,args.seed_run,args.seed_checkpoint,args.config,args.corpus]
    files.extend(Path('src')/name for name in ('relation_repair.py','evaluate_relations_dev.py','repair_contracts.py',
                  'evidence_repair.py','sentence_windows.py','context_rerank.py','llm_client.py','answer_assembly.py',
                  'evaluate_step4_dev.py','eval_generation.py','metrics.py','run_step3_baselines.py'))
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
    index=build_sentence_index(load_jsonl(args.corpus),config,args.embedding_cache_dir) if any(
        should_route(row['question'],seed_records[row['id']]['trace']) for row in pending) else None
    for position,row in enumerate(pending,len(completed)+1):
        current_id=row['id']
        def log(record):
            with (args.out_dir/'api_usage.jsonl').open('a') as handle:handle.write(json.dumps({'id':current_id,**record})+'\n')
        budget=RepairBudget(gateway_model(config,log),config['relation_repair']['max_model_calls'],config['relation_repair']['max_seconds'])
        answers,titles,trace=repair_answer(row['question'],row['answers'],seed_records[current_id]['trace'],index,config,budget)
        prediction={**row,'answers':answers,'context_titles':titles}
        record={'prediction':prediction,'trace':trace}
        with checkpoint.open('a') as handle:handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        completed.append(record)
        print(f'Roles {current_id}: {position}/{len(seeds)}, {trace["model_calls"]} calls, {trace["stop_reason"]}',flush=True)
    if len(completed)!=len(gold):
        print('Smoke checkpoint saved; resume without --limit for full dev metrics.',flush=True);return
    metrics={'typed_repair_65':write_run(directory/'typed_repair_65.jsonl',gold,seeds),
             'relation_repair':write_run(directory/'relation_repair.jsonl',gold,[r['prediction'] for r in completed])}
    write_json(args.out_dir/'dev_metrics.json',metrics)
    calls=load_jsonl(args.out_dir/'api_usage.jsonl') if (args.out_dir/'api_usage.jsonl').exists() else []
    traces=[r['trace'] for r in completed]
    summary={'questions':len(gold),'routes':dict(Counter(t['route'] for t in traces)),
             'stop_reasons':dict(Counter(t['stop_reason'] for t in traces)),
             'api_calls':len(calls),'api_failures':sum(not c['ok'] for c in calls),
             'calls_by_stage':dict(Counter(c['stage'] for c in calls)),
             'tokens':{k:sum((c.get('usage') or {}).get(k,0) or 0 for c in calls) for k in ('prompt_tokens','completion_tokens','total_tokens')},
             'searches':sum(t.get('searches',0) for t in traces),'entity_reads':sum(t.get('reads',0) for t in traces),
             'max_working_words':max(t.get('working_words',0) for t in traces),
             'max_observed_words':max(t.get('observed_words',0) for t in traces),
             'mean_additional_seconds':sum(t['elapsed_seconds'] for t in traces)/len(traces),
             'max_additional_seconds':max(t['elapsed_seconds'] for t in traces)}
    write_json(args.out_dir/'execution_summary.json',summary)
    print(json.dumps({k:v['overall']['exact_match'] for k,v in metrics.items()}),flush=True)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
