"""Paired dev evaluation of an evidence-repair agent seeded by the saved 40% system."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from evidence_repair import RepairBudget, gateway_model, repair_answer
from sentence_windows import build_sentence_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--seed-run", type=Path, default=Path("runs/improvements/dev/combined_improvements.jsonl"))
    parser.add_argument("--seed-checkpoint", type=Path, default=Path("runs/improvements/dev/combined_improvements.checkpoint.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("runs/improvements/config.json"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--embedding-cache-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/evidence_repair"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repair-version", choices=("legacy", "typed"), default="legacy")
    parser.add_argument("--previous-run", type=Path, help="Saved repair comparator on the same fixed dev questions")
    args = parser.parse_args()
    if args.questions.name != "questions_dev.jsonl":
        raise ValueError("Repair development is dev-only; never tune on test")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    repair_function = repair_answer
    if args.repair_version == "typed":
        from typed_repair import repair_answer as repair_function
    gold, seeds = load_jsonl(args.questions), load_jsonl(args.seed_run)
    errors = validate_run(gold, seeds)
    if errors:
        raise ValueError("Invalid saved comparator: " + "; ".join(errors))
    if [(row["id"],row["question"]) for row in gold] != [(row["id"],row["question"]) for row in seeds]:
        raise ValueError("Saved run does not match fixed dev order")
    seed_records = {record["prediction"]["id"]: record for record in load_jsonl(args.seed_checkpoint)}
    if any(seed_records[row["id"]]["prediction"] != row for row in seeds):
        raise ValueError("Seed traces and predictions disagree")
    config = json.loads(args.config.read_text())
    config["evidence_repair"] = {"max_model_calls": 8, "max_seconds": 50, "max_search_rounds": 2,
                                  "max_evidence_words": 2000, **config.get("evidence_repair", {})}
    files = [args.questions,args.seed_run,args.seed_checkpoint,args.config,args.corpus]
    previous = load_jsonl(args.previous_run) if args.previous_run else None
    if previous is not None:
        if validate_run(gold, previous) or [(r['id'], r['question']) for r in previous] != [(r['id'], r['question']) for r in gold]:
            raise ValueError("Previous repair run differs from fixed dev questions")
        files.append(args.previous_run)
    config['evidence_repair']['version'] = args.repair_version
    files.extend(Path('src')/name for name in ('evidence_repair.py','evaluate_repair_dev.py','answer_assembly.py',
                 'sentence_windows.py','context_rerank.py','llm_client.py'))
    if args.repair_version == "typed":
        files.extend(Path('src')/name for name in ('typed_repair.py','repair_contracts.py'))
    inputs = {str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    inputs['repair_version'] = args.repair_version
    args.out_dir.mkdir(parents=True,exist_ok=True)
    manifest = args.out_dir/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise ValueError("Repair inputs or code changed; use a fresh --out-dir")
    write_json(manifest,inputs)
    write_json(args.out_dir/'config.json',config)
    directory = args.out_dir/'dev'
    directory.mkdir(exist_ok=True)
    checkpoint = directory/'checkpoint.jsonl'
    completed = load_jsonl(checkpoint) if checkpoint.exists() else []
    if [(r['prediction']['id'],r['prediction']['question']) for r in completed] != [(r['id'],r['question']) for r in seeds[:len(completed)]]:
        raise ValueError("Repair checkpoint differs from fixed dev order")
    count = min(len(seeds),args.limit or len(seeds))
    if len(completed) < count:
        index = build_sentence_index(load_jsonl(args.corpus),config,args.embedding_cache_dir)
        for position,row in enumerate(seeds[len(completed):count],len(completed)+1):
            current_id=row['id']
            def log(record):
                with (args.out_dir/'api_usage.jsonl').open('a') as handle:
                    handle.write(json.dumps({'id':current_id,'time':datetime.now(timezone.utc).isoformat(),**record})+'\n')
            budget=RepairBudget(gateway_model(config,log),config['evidence_repair']['max_model_calls'],config['evidence_repair']['max_seconds'])
            answers,titles,trace=repair_function(row['question'],row['answers'],seed_records[current_id]['trace'],index,config,budget)
            prediction={**row,'answers':answers,'context_titles':titles}
            record={'prediction':prediction,'trace':trace}
            with checkpoint.open('a') as handle:
                handle.write(json.dumps(record,ensure_ascii=False)+'\n')
            completed.append(record)
            print(f"Repair {current_id}: {position}/{len(seeds)}, {trace['model_calls']} calls, {trace['stop_reason']}",flush=True)
    if len(completed) != len(gold):
        print('Smoke checkpoint saved. Resume without --limit for full dev metrics.',flush=True)
        return
    predictions=[r['prediction'] for r in completed]
    local_stops={'seed_supported','reference_repair_supported','local_repair_supported'}
    # This is the exact shared-prefix ablation: retrieval starts only after
    # the local repair prefix failed to produce a verified answer.
    local_predictions=[{**seed,'answers':record['prediction']['answers'] if record['trace']['stop_reason'] in local_stops
                        else [{'answer_candidate':'unanswerable','sources':[]}]}
                       for seed,record in zip(seeds,completed)]
    metrics={'combined_improvements':write_run(directory/'combined_improvements.jsonl',gold,seeds),
             'local_only_repair':write_run(directory/'local_only_repair.jsonl',gold,local_predictions),
             'evidence_repair':write_run(directory/'evidence_repair.jsonl',gold,predictions)}
    if previous is not None:
        metrics['previous_evidence_repair'] = write_run(directory/'previous_evidence_repair.jsonl',gold,previous)
    write_json(args.out_dir/'dev_metrics.json',metrics)
    api=load_jsonl(args.out_dir/'api_usage.jsonl')
    successful=[r for r in api if r['ok']]
    traces=[r['trace'] for r in completed]
    actions=[a for t in traces for a in t['actions']]
    summary={'questions':len(predictions),'api_calls':len(api),'api_failures':len(api)-len(successful),
             'calls_by_stage':dict(Counter(r['stage'] for r in api)),
             'stop_reasons':dict(Counter(t['stop_reason'] for t in traces)),
             'executed_searches':sum('executed_query' in a for a in actions),
             'blocked_actions':sum('blocked' in a for a in actions),
             'verified_bridges':sum(b['status']=='SUPPORTED' for t in traces for b in t['bridge_checks']),
             'rejected_bridges':sum(b['status']!='SUPPORTED' for t in traces for b in t['bridge_checks']),
             'tokens':{key:sum((r.get('usage') or {}).get(key,0) or 0 for r in successful)
                      for key in ('prompt_tokens','completion_tokens','total_tokens')},
             'mean_question_seconds':sum(t['elapsed_seconds'] for t in traces)/len(traces),
             'max_question_seconds':max(t['elapsed_seconds'] for t in traces)}
    if args.repair_version == 'typed':
        summary['type_rejections'] = sum(len(t['type_rejections']) for t in traces)
        summary['component_retries'] = sum(len(t['component_attempts']) for t in traces)
    write_json(args.out_dir/'execution_summary.json',summary)
    print(json.dumps(metrics,indent=2),flush=True)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
