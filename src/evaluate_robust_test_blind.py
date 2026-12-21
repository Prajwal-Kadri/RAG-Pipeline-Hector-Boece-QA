"""Blind test evaluation for the robust pipeline.

Runs answer_final_question on data/questions_test.jsonl and writes predictions
and eval_generation.py metrics strictly to disk without printing any test data,
predictions, or scores to stdout/stderr.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from eval_generation import evaluate, format_report, load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from final_pipeline import answer_final_question, resolve_final_config
from robust_pipeline import warm_robust_models
from run_step3_baselines import compute_false_abstention_rate
from sentence_windows import build_sentence_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=Path('runs/robust_v3_test'))
    parser.add_argument('--embedding-cache-dir', type=Path, default=Path('/tmp/hw4_sentence_cache'))
    args = parser.parse_args()

    question_file = Path('data/questions_test.jsonl')
    corpus_file = Path('data/corpus.jsonl')
    config_file = Path('config.json')

    gold = load_jsonl(question_file)
    config = resolve_final_config(json.loads(config_file.read_text(encoding='utf-8')))
    if config['final_engine'] != 'robust':
        raise ValueError('Blind test evaluation requires final_engine == robust')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_dir = args.out_dir / 'test'
    test_dir.mkdir(parents=True, exist_ok=True)

    index = build_sentence_index(load_jsonl(corpus_file), config, args.embedding_cache_dir)
    warm_robust_models(config)
    valid_titles = {a['title'] for a in index.articles}

    predictions = []
    errors_count = 0
    for idx, row in enumerate(gold, 1):
        def log(record):
            with (args.out_dir / 'api_usage.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'idx': idx, 'time': datetime.now(timezone.utc).isoformat(), **record}) + '\n')

        started = perf_counter()
        try:
            answers, titles, _ = answer_final_question(
                row['question'],
                config,
                index,
                valid_titles=valid_titles,
                log_fn=log,
            )
        except Exception:
            errors_count += 1
            answers = [{'answer_candidate': '__INFERENCE_ERROR__', 'sources': []}]
            titles = []
        predictions.append({
            'id': row['id'],
            'question': row['question'],
            'answers': answers,
            'context_titles': titles,
        })
        _ = perf_counter() - started

    run_path = test_dir / 'robust.jsonl'
    metrics = write_run(run_path, gold, predictions)
    write_json(args.out_dir / 'test_metrics.json', metrics)

    # Write human-readable eval_generation report to disk only (never print scores to stdout).
    run_rows = load_jsonl(run_path)
    val_errors = validate_run(gold, run_rows)
    report_text = format_report(evaluate(gold, run_rows))
    far = compute_false_abstention_rate(gold, run_rows)
    lines = [
        f'=== test/robust ({run_path}) ===',
        report_text,
        f'false_abstention_rate={far:.4f}',
        f'inference_errors={errors_count}',
    ]
    if val_errors:
        lines.append('VALIDATION ERRORS: ' + '; '.join(val_errors[:5]))
    (args.out_dir / 'test_scores.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Blind test run completed: {len(predictions)}/{len(gold)} processed (inference_errors={errors_count}).', flush=True)
    print(f'Scores written strictly to {args.out_dir / "test_scores.txt"} (not displayed).', flush=True)


if __name__ == '__main__':
    main()
