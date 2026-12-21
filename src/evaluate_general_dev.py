"""Fresh general-agent inference on fixed dev only; no cached answer inputs."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path

from eval_generation import load_jsonl
from evaluate_step4_dev import write_json, write_run
from general_agent import answer_question
from evidence_repair import RepairResponseError
from sentence_windows import build_sentence_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('config.general_agent.json'))
    parser.add_argument('--corpus', type=Path, default=Path('data/corpus.jsonl'))
    parser.add_argument('--out-dir', type=Path, default=Path('runs/general_agent'))
    parser.add_argument('--embedding-cache-dir', type=Path)
    args = parser.parse_args()
    questions = Path('data/questions_dev.jsonl')
    config = json.loads(args.config.read_text())
    gold = load_jsonl(questions)
    inputs = [questions, args.config, args.corpus, *sorted(Path('src').glob('*.py'))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / 'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        previous = json.loads(manifest.read_text())
        changed = {p for p in set(previous) | set(hashes) if previous.get(p) != hashes.get(p)}
        # Evaluation-only error accounting can resume an unchanged inference
        # prefix. Changes to any question, corpus, model config or agent module
        # still require an entirely new run.
        if changed != {'src/evaluate_general_dev.py'}:
            raise ValueError('Inference inputs/code changed; use a fresh output directory')
        with (args.out_dir / 'runner_updates.jsonl').open('a') as handle:
            handle.write(json.dumps({'before': previous['src/evaluate_general_dev.py'],
                                     'after': hashes['src/evaluate_general_dev.py'],
                                     'reason': 'Explicit structural-error accounting; inference unchanged'}) + '\n')
    write_json(manifest, hashes)
    write_json(args.out_dir / 'config.json', config)
    directory = args.out_dir / 'dev'; directory.mkdir(exist_ok=True)
    checkpoint = directory / 'checkpoint.jsonl'
    done = load_jsonl(checkpoint) if checkpoint.exists() else []
    if [(r['prediction']['id'], r['prediction']['question']) for r in done] != [(r['id'], r['question']) for r in gold[:len(done)]]:
        raise ValueError('Checkpoint differs from fixed dev question order')
    index = build_sentence_index(load_jsonl(args.corpus), config, args.embedding_cache_dir) if len(done) < len(gold) else None
    for row in gold[len(done):]:
        current_calls = []
        def log(record):
            current_calls.append(record)
            with (args.out_dir / 'api_usage.jsonl').open('a') as handle:
                handle.write(json.dumps({'id': row['id'], 'time': datetime.now(timezone.utc).isoformat(), **record}) + '\n')
        # Gold fields are intentionally not forwarded to inference.
        failure = None
        try:
            answer, trace = answer_question(row['question'], index, config, on_record=log)
        except RepairResponseError as exc:
            failure = {'type': type(exc).__name__, 'message': str(exc)}
            # A sentinel is explicitly a failed inference, never a successful
            # unanswerable prediction. It receives zero EM, including on
            # unanswerable questions, and is not a deployable answer.
            answer = {'answer_candidate': '__INFERENCE_ERROR__', 'sources': []}
            trace = {'evidence': [], 'model_calls': len(current_calls),
                     'stop_reason': 'inference_error', 'searches': 0, 'reads': 0,
                     'alternatives': 0, 'backtracks': [], 'elapsed_seconds': 0,
                     'working_words': 0, 'observed_words': 0}
        prediction = {'id': row['id'], 'question': row['question'], 'answers': [answer],
                      'context_titles': list(dict.fromkeys(e['title'] for e in trace['evidence']))}
        record = {'prediction': prediction, 'trace': trace}
        if failure:
            record['inference_error'] = failure
        with checkpoint.open('a') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        done.append(record)
        print(f'General {row["id"]}: {len(done)}/{len(gold)}, {trace["model_calls"]} calls, {trace["stop_reason"]}', flush=True)
    metrics = write_run(directory / 'general_agent.jsonl', gold, [r['prediction'] for r in done])
    write_json(args.out_dir / 'dev_metrics.json', metrics)
    calls = load_jsonl(args.out_dir / 'api_usage.jsonl') if (args.out_dir / 'api_usage.jsonl').exists() else []
    traces = [r['trace'] for r in done]
    full_traces = [r['trace'] for r in done if 'inference_error' not in r]
    summary = {'questions': len(done), 'inference_errors': sum('inference_error' in r for r in done),
               'error_traces_incomplete': True,
               'full_traces': len(full_traces),
               'planner_fallbacks_in_full_traces': sum(bool(t['plan'].get('planner_fallback')) for t in full_traces),
               'api_attempts': len(calls), 'api_failures': sum(not c['ok'] for c in calls),
               'calls_by_stage': dict(Counter(c['stage'] for c in calls)),
               'tokens': {k: sum((c.get('usage') or {}).get(k, 0) or 0 for c in calls)
                         for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
               'stop_reasons': dict(Counter(t['stop_reason'] for t in traces)),
               'repair_searches': sum(t['searches'] for t in traces), 'entity_reads': sum(t['reads'] for t in traces),
               'alternative_attempts': sum(t['alternatives'] for t in traces),
               'backtracks': sum(len(t['backtracks']) for t in traces),
               'mean_seconds_full_traces': sum(t['elapsed_seconds'] for t in full_traces) / len(full_traces) if full_traces else None,
               'max_seconds_full_traces': max((t['elapsed_seconds'] for t in full_traces), default=None),
               'tool_counts_are_lower_bounds_due_to_error_traces': bool(len(full_traces) != len(traces)),
               'max_calls': max(t['model_calls'] for t in traces),
               'max_working_words': max(t['working_words'] for t in traces),
               'max_observed_words': max(t['observed_words'] for t in traces)}
    write_json(args.out_dir / 'execution_summary.json', summary)
    print(json.dumps(metrics), flush=True)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
