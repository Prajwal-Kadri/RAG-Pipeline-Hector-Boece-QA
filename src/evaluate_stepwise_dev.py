"""Paired dev-only controller addon; upstream extract/assemble answers stay fixed."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from openai import APIError
from agentic_ensemble import shared_evidence
from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from evidence_repair import RepairBudget, RepairResponseError, gateway_model
from sentence_windows import build_sentence_index
from stepwise_multihop import DEFAULTS, repair_missing_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('runs/stepwise_multihop'))
    parser.add_argument('--embedding-cache-dir', type=Path)
    args = parser.parse_args()
    questions = Path('data/questions_dev.jsonl')
    seed_run = Path('runs/relation_repair/dev/relation_repair.jsonl')
    role_file = Path('runs/relation_repair/dev/checkpoint.jsonl')
    typed_file = Path('runs/typed_repair/dev/checkpoint.jsonl')
    cfg_file = Path('runs/relation_repair/config.json')
    corpus = Path('data/corpus.jsonl')
    gold, seeds = load_jsonl(questions), load_jsonl(seed_run)
    if validate_run(gold, seeds) or [(r['id'], r['question']) for r in gold] != [(r['id'], r['question']) for r in seeds]:
        raise ValueError('Seed predictions do not match the fixed dev split')
    roles = {r['prediction']['id']: r for r in load_jsonl(role_file)}
    typed = {r['prediction']['id']: r for r in load_jsonl(typed_file)}
    if any(roles[r['id']]['prediction'] != r or typed[r['id']]['prediction']['question'] != r['question'] for r in seeds):
        raise ValueError('Seed evidence does not match fixed dev predictions')
    config = json.loads(cfg_file.read_text())
    config['generation']['temperature'] = 0
    config['stepwise_multihop'] = DEFAULTS.copy()
    if config['generation']['model_name'] != 'us.meta.llama3-1-8b-instruct-v1:0':
        raise ValueError('Required assignment model differs')
    files = [questions, seed_run, role_file, typed_file, cfg_file, corpus]
    files += [Path('src') / name for name in ('stepwise_multihop.py', 'evaluate_stepwise_dev.py', 'agentic_ensemble.py',
              'relation_repair.py', 'repair_contracts.py', 'evidence_repair.py', 'answer_assembly.py',
              'sentence_windows.py', 'context_rerank.py', 'llm_client.py', 'eval_generation.py',
              'evaluate_step4_dev.py', 'metrics.py', 'run_step3_baselines.py')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / 'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError('Inputs/code changed; use a fresh output directory')
    write_json(manifest, hashes); write_json(args.out_dir / 'config.json', config)
    directory = args.out_dir / 'dev'; directory.mkdir(exist_ok=True)
    checkpoint = directory / 'checkpoint.jsonl'
    done = load_jsonl(checkpoint) if checkpoint.exists() else []
    if [(r['prediction']['id'], r['prediction']['question']) for r in done] != [(r['id'], r['question']) for r in seeds[:len(done)]]:
        raise ValueError('Checkpoint differs from dev order')
    index = build_sentence_index(load_jsonl(corpus), config, args.embedding_cache_dir) if len(done) < len(seeds) else None
    for row in seeds[len(done):]:
        calls = []
        def log(record):
            calls.append(record)
            with (args.out_dir / 'api_usage.jsonl').open('a') as handle:
                handle.write(json.dumps({'id': row['id'], 'time': datetime.now(timezone.utc).isoformat(), **record})+'\n')
        budget = RepairBudget(gateway_model(config, log), DEFAULTS['max_calls'], DEFAULTS['max_seconds'])
        observed, _ = shared_evidence(roles[row['id']]['trace'], typed[row['id']]['trace'])
        plan = typed[row['id']]['trace']['plan']
        error = None
        try:
            answers, trace = repair_missing_answer(row['question'], row['answers'], observed, plan, index, config, budget)
        except (RepairResponseError, APIError) as exc:
            error = {'type': type(exc).__name__}
            answers = [{'answer_candidate': '__INFERENCE_ERROR__', 'sources': []}]
            trace = {'route': 'error', 'stop_reason': 'inference_error', 'model_calls': len(calls)}
        record = {'prediction': {**row, 'answers': answers}, 'trace': trace}
        if error:
            record['inference_error'] = error
        with checkpoint.open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False)+'\n')
        done.append(record)
        print(f'Stepwise {row["id"]}: {len(done)}/{len(seeds)}, {trace["model_calls"]} calls, {trace["stop_reason"]}', flush=True)
    metrics = {'preserved_upstream': write_run(directory/'preserved_upstream.jsonl', gold, seeds),
               'stepwise_multihop': write_run(directory/'stepwise_multihop.jsonl', gold, [r['prediction'] for r in done])}
    write_json(args.out_dir/'dev_metrics.json', metrics)
    calls = load_jsonl(args.out_dir/'api_usage.jsonl')
    traces = [r['trace'] for r in done]
    summary = {'questions': len(done), 'api_calls': len(calls), 'api_failures': sum(not c['ok'] for c in calls),
               'inference_errors': sum('inference_error' in r for r in done),
               'calls_by_stage': dict(Counter(c['stage'] for c in calls)),
               'tokens': {k: sum((c.get('usage') or {}).get(k, 0) or 0 for c in calls)
                         for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
               'routes': dict(Counter(t['route'] for t in traces)),
               'stop_reasons': dict(Counter(t['stop_reason'] for t in traces)),
               'searches': sum(t.get('searches', 0) for t in traces), 'reads': sum(t.get('reads', 0) for t in traces),
               'verified_links': sum(c['verdict']['status']=='SUPPORTED' for t in traces for c in t.get('bridge_checks', [])),
               'backtracks': sum(len(t.get('backtracks', [])) for t in traces),
               'max_calls': max(t['model_calls'] for t in traces),
               'max_working_words': max(t.get('working_words', 0) for t in traces),
               'max_observed_words': max(t.get('observed_words', 0) for t in traces)}
    write_json(args.out_dir/'execution_summary.json', summary)
    print(json.dumps(metrics), flush=True); print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
