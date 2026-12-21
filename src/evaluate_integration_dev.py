"""Compare merged teammate changes and integrated window/assembly/repair on fixed dev."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter

from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from evidence_repair import RepairBudget, gateway_model
from integrated_rag import answer_integrated_question
from llm_client import get_gateway_client
from pipeline import answer_single_question
from retrieve_rrf import build_retriever
from sentence_windows import build_sentence_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--questions', type=Path, default=Path('data/questions_dev.jsonl'))
    parser.add_argument('--config', type=Path, default=Path('config.json'))
    parser.add_argument('--corpus', type=Path, default=Path('data/corpus.jsonl'))
    parser.add_argument('--rrf-run', type=Path, default=Path('runs/dev/rrf.jsonl'))
    parser.add_argument('--plans', type=Path, default=Path('runs/improvements/dev/requirement_plans.jsonl'))
    parser.add_argument('--previous', type=Path, default=Path('runs/evidence_repair/dev/evidence_repair.jsonl'))
    parser.add_argument('--out-dir', type=Path, default=Path('runs/teammate_integration'))
    parser.add_argument('--embedding-cache-dir', type=Path)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.questions.name != 'questions_dev.jsonl':
        raise ValueError('Integration experiments are dev-only; never tune on test')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    gold = load_jsonl(args.questions)
    previous = load_jsonl(args.previous)
    if validate_run(gold, previous) or [(r['id'], r['question']) for r in gold] != [(r['id'], r['question']) for r in previous]:
        raise ValueError('Previous comparator does not match the fixed dev split')
    config = json.loads(args.config.read_text())
    config['sentence_windows'] = {'target_words': 100, 'overlap_units': 1, 'neighbor_units': 1,
                                  'context_word_budget': 1000, **config.get('sentence_windows', {})}
    config['answer_assembly'] = {'max_requirements': 4, 'max_candidates': 5, 'max_answer_words': 140,
                                 **config.get('answer_assembly', {})}
    config['evidence_repair'] = {'max_model_calls': 8, 'max_seconds': 50, 'max_search_rounds': 2,
                                 'max_evidence_words': 2000, **config.get('evidence_repair', {})}
    # Match the teammate's live citation setting, without changing root config.
    config['cite']['top_only'] = True
    inputs = [args.questions, args.config, args.corpus, args.rrf_run, args.plans, args.previous, *sorted(Path('src').glob('*.py'))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError('Integration inputs/code changed; use a fresh --out-dir')
    write_json(manifest, hashes)
    write_json(args.out_dir/'config.json', config)
    write_json(args.out_dir/'git_provenance.json', {
        'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'upstream': subprocess.check_output(['git', 'rev-parse', 'origin/main'], text=True).strip(),
        'source_hashes_are_authoritative': True})
    modes = ('merged_baseline', 'merged_step4', 'integrated')
    directory = args.out_dir/'dev'
    directory.mkdir(exist_ok=True)
    checkpoints = {mode: directory/f'{mode}.checkpoint.jsonl' for mode in modes}
    completed = {}
    expected = [(r['id'], r['question']) for r in gold]
    for mode, path in checkpoints.items():
        rows = load_jsonl(path) if path.exists() else []
        if [(r['prediction']['id'], r['prediction']['question']) for r in rows] != expected[:len(rows)]:
            raise ValueError('Checkpoint order differs from fixed dev: '+mode)
        completed[mode] = {r['prediction']['id']: r for r in rows}
    plans = {r['id']: r for r in load_jsonl(args.plans)}
    if any(plans[r['id']]['question'] != r['question'] for r in gold):
        raise ValueError('Saved inference plans differ from fixed dev questions')
    pools = {r['id']: r for r in load_jsonl(args.rrf_run)}
    if any(pools[r['id']]['question'] != r['question'] for r in gold):
        raise ValueError('Saved first-pass retrieval differs from fixed dev questions')
    count = min(len(gold), args.limit or len(gold))
    retriever, index = None, None
    if any(r['id'] not in completed['merged_step4'] for r in gold[:count]):
        started = perf_counter()
        print('Building fixed-chunk index for merged Step 4', flush=True)
        retriever = build_retriever(load_jsonl(args.corpus), config)
        print(f'Fixed-chunk index ready in {perf_counter()-started:.2f}s', flush=True)
    if any(r['id'] not in completed['integrated'] for r in gold[:count]):
        started = perf_counter()
        index = build_sentence_index(load_jsonl(args.corpus), config, args.embedding_cache_dir)
        print(f'Window index ready in {perf_counter()-started:.2f}s', flush=True)
    client = get_gateway_client()
    original_create = client.chat.completions.create
    current_id, phase = None, None
    def log(record):
        with (args.out_dir/'api_usage.jsonl').open('a') as handle:
            handle.write(json.dumps({'id': current_id, 'phase': phase, **record})+'\n')
    def logged_create(*positional, **kwargs):
        record = {'requested_model': kwargs.get('model')}
        try:
            response = original_create(*positional, **kwargs)
        except Exception as exc:
            log({**record, 'ok': False, 'error_type': type(exc).__name__})
            raise
        log({**record, 'ok': True, 'response_model': response.model,
             'usage': response.usage.model_dump() if response.usage else None,
             'content': response.choices[0].message.content})
        return response
    client.chat.completions.create = logged_create
    try:
        for position, row in enumerate(gold[:count], 1):
            current_id = row['id']
            for mode in modes:
                if current_id in completed[mode]:
                    continue
                phase = mode
                started = perf_counter()
                trace = {}
                if mode == 'integrated':
                    budget = lambda: RepairBudget(gateway_model(config, log), config['evidence_repair']['max_model_calls'],
                                                   config['evidence_repair']['max_seconds'])
                    answers, titles, trace = answer_integrated_question(
                        row['question'], config, index, plans[current_id]['plan'], budget)
                else:
                    answers, titles = answer_single_question(
                        row['question'], config, rrf_pool=pools[current_id]['contexts'], retriever=retriever,
                        use_multihop=mode=='merged_step4', use_abstain=mode=='merged_step4',
                        use_cite=mode=='merged_step4', trace=trace)
                trace['elapsed_seconds'] = perf_counter()-started
                prediction = {'id': current_id, 'question': row['question'], 'type': row['type'],
                              'answers': answers, 'context_titles': titles}
                record = {'prediction': prediction, 'trace': trace}
                with checkpoints[mode].open('a') as handle:
                    handle.write(json.dumps(record, ensure_ascii=False)+'\n')
                completed[mode][current_id] = record
                print(f'{mode} {current_id}: {position}/{len(gold)} complete ({trace["elapsed_seconds"]:.2f}s)', flush=True)
    finally:
        client.chat.completions.create = original_create
    if any(len(completed[mode]) != len(gold) for mode in modes):
        print('Smoke checkpoints saved; resume without --limit for full dev metrics.', flush=True)
        return
    metrics = {'previous_evidence_repair': write_run(directory/'previous_evidence_repair.jsonl', gold, previous)}
    for mode in modes:
        rows = [completed[mode][r['id']]['prediction'] for r in gold]
        metrics[mode] = write_run(directory/f'{mode}.jsonl', gold, rows)
    for name, field in [('integrated_before_postprocessing', 'repaired_answers'), ('integrated_after_citation', 'cited_answers')]:
        rows = [{**completed['integrated'][r['id']]['prediction'],
                 'answers': completed['integrated'][r['id']]['trace'][field]} for r in gold]
        metrics[name] = write_run(directory/f'{name}.jsonl', gold, rows)
    write_json(args.out_dir/'dev_metrics.json', metrics)
    calls = load_jsonl(args.out_dir/'api_usage.jsonl')
    summary = {'questions': len(gold), 'api_calls': len(calls), 'api_failures': sum(not c['ok'] for c in calls),
               'calls_by_phase': dict(Counter(c['phase'] for c in calls)),
               'tokens': {k: sum((c.get('usage') or {}).get(k, 0) or 0 for c in calls)
                          for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
               'timing_seconds': {mode: {'mean': sum(r['trace']['elapsed_seconds'] for r in completed[mode].values())/len(gold),
                                         'max': max(r['trace']['elapsed_seconds'] for r in completed[mode].values())}
                                  for mode in modes}}
    write_json(args.out_dir/'execution_summary.json', summary)
    print(json.dumps({name: value['overall']['exact_match'] for name, value in metrics.items()}), flush=True)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
