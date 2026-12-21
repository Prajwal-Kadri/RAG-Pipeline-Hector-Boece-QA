"""One frozen, fresh-inference dev measurement; no test-file argument."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from eval_generation import load_jsonl
from evaluate_step4_dev import write_json, write_run
from final_pipeline import answer_final_question, resolve_final_config
from robust_pipeline import Policy, warm_robust_models
from sentence_windows import build_sentence_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('runs/robust_frozen_dev'))
    parser.add_argument('--embedding-cache-dir', type=Path)
    args = parser.parse_args()
    question_file = Path('data/questions_dev.jsonl')
    corpus_file = Path('data/corpus.jsonl')
    config_file = Path('config.json')
    gold = load_jsonl(question_file)
    config = resolve_final_config(json.loads(config_file.read_text()))
    if config['final_engine'] != 'robust':
        raise ValueError('This measurement requires the frozen robust engine')
    files = [question_file, corpus_file, config_file]
    files += [Path('src')/name for name in ('robust_pipeline.py', 'final_pipeline.py',
        'evaluate_robust_dev.py', 'sentence_windows.py', 'context_rerank.py', 'llm_client.py',
        'retrieve_rrf.py', 'eval_generation.py', 'evaluate_step4_dev.py', 'metrics.py', 'run_step3_baselines.py')]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError('Frozen inputs/code differ; do not mix incompatible checkpoints')
    write_json(manifest, hashes)
    write_json(args.out_dir/'policy.json', asdict(Policy()))
    directory = args.out_dir/'dev'; directory.mkdir(exist_ok=True)
    checkpoint = directory/'checkpoint.jsonl'
    done = load_jsonl(checkpoint) if checkpoint.exists() else []
    expected = [(r['id'], r['question']) for r in gold]
    if [(r['prediction']['id'], r['prediction']['question']) for r in done] != expected[:len(done)]:
        raise ValueError('Checkpoint differs from the fixed dev order')
    if len(done) < len(gold):
        print('Preparing corpus index and optional local assessment; inference is frozen.', flush=True)
        index = build_sentence_index(load_jsonl(corpus_file), config, args.embedding_cache_dir)
        warm_robust_models(config)
        write_json(args.out_dir/'config.json', config)
        print(f'Local NLI ready: {config["robust_runtime"]["nli_ready"]}', flush=True)
        valid_titles = {a['title'] for a in index.articles}
        for row in gold[len(done):]:
            calls = []
            def log(record):
                calls.append(record)
                with (args.out_dir/'api_usage.jsonl').open('a') as handle:
                    handle.write(json.dumps({'id': row['id'], 'time': datetime.now(timezone.utc).isoformat(), **record})+'\n')
            started = perf_counter(); error = None
            try:
                # Only question/corpus/runtime config enter inference. Gold is
                # used below for scoring, never for retrieval or generation.
                answers, titles, trace = answer_final_question(row['question'], config, index,
                    valid_titles=valid_titles, log_fn=log)
            except Exception as exc:
                error = {'type': type(exc).__name__}
                answers = [{'answer_candidate': '__INFERENCE_ERROR__', 'sources': []}]
                titles = []
                trace = {'stop_reason': 'inference_error', 'generation_calls': len(calls),
                         'elapsed_seconds': perf_counter()-started}
            record = {'prediction': {'id': row['id'], 'question': row['question'],
                       'answers': answers, 'context_titles': titles}, 'trace': trace}
            if error:
                record['inference_error'] = error
            with checkpoint.open('a') as handle:
                handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            done.append(record)
            print(f'Frozen dev {len(done)}/{len(gold)}: {trace["stop_reason"]}', flush=True)
    metrics = write_run(directory/'robust.jsonl', gold, [r['prediction'] for r in done])
    write_json(args.out_dir/'dev_metrics.json', metrics)
    calls = load_jsonl(args.out_dir/'api_usage.jsonl') if (args.out_dir/'api_usage.jsonl').exists() else []
    traces = [r['trace'] for r in done]
    summary = {'questions': len(done), 'fresh_inference': True,
               'inference_errors': sum('inference_error' in r for r in done),
               'api_attempts': len(calls), 'api_failures': sum(not c['ok'] for c in calls),
               'tokens': {k: sum((c.get('usage') or {}).get(k, 0) or 0 for c in calls)
                         for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
               'stop_reasons': dict(Counter(t['stop_reason'] for t in traces)),
               'max_generation_calls': max(t['generation_calls'] for t in traces),
               'mean_seconds': sum(t['elapsed_seconds'] for t in traces)/len(traces),
               'max_seconds': max(t['elapsed_seconds'] for t in traces),
               'max_working_words': max(t.get('working_words', 0) for t in traces),
               'max_observed_words': max(t.get('observed_words', 0) for t in traces),
               'no_prompt_or_policy_sweep': True}
    write_json(args.out_dir/'execution_summary.json', summary)
    print(json.dumps(metrics), flush=True)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
