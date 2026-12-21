"""Calibrate the merged system's abstention gate on saved dev inference, without API calls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import abstain_rows, calibrate_abstention, write_json, write_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('runs/teammate_integration'))
    parser.add_argument('--questions', type=Path, default=Path('data/questions_dev.jsonl'))
    args = parser.parse_args()
    if args.questions.name != 'questions_dev.jsonl':
        raise ValueError('Calibration accepts dev only; never calibrate on test')
    checkpoint = args.run_dir/'dev/integrated.checkpoint.jsonl'
    config_path = args.run_dir/'config.json'
    gold = load_jsonl(args.questions)
    records = load_jsonl(checkpoint)
    rows = [{**record['prediction'], 'answers': record['trace']['cited_answers']} for record in records]
    if validate_run(gold, rows) or [(r['id'], r['question']) for r in gold] != [(r['id'], r['question']) for r in rows]:
        raise ValueError('Saved predictions must cover the complete fixed dev split in order')
    features = {r['prediction']['id']: r['trace']['abstention_features'] for r in records}
    config = json.loads(config_path.read_text())
    inputs = [Path(__file__), args.questions, checkpoint, config_path,
              ROOT/'src/evaluate_step4_dev.py', ROOT/'src/answer_rerank.py',
              ROOT/'src/eval_generation.py', ROOT/'src/metrics.py', ROOT/'src/run_step3_baselines.py']
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    output = args.run_dir/'calibration'
    output.mkdir(exist_ok=True)
    manifest = output/'inputs.json'
    if manifest.exists() and json.loads(manifest.read_text()) != hashes:
        raise ValueError('Calibration inputs changed; use a fresh run directory')
    write_json(manifest, hashes)
    chosen, trials = calibrate_abstention(gold, rows, features, config)
    predictions = abstain_rows(rows, features, chosen)
    metrics = write_run(output/'integrated_calibrated.jsonl', gold, predictions)
    write_json(output/'config.json', chosen)
    write_json(output/'threshold_trials.json', trials)
    summary = {'split': 'dev', 'calibrated_and_evaluated_on_same_split': True,
               'new_api_calls': 0,
               'selection': 'Maximize dev EM with false abstention <= 1/3; ties prefer lower FAR, then lower threshold',
               'agreement_votes_disabled': 'Repeated candidates are not independent samples',
               'old_abstain': config['abstain'], 'chosen_abstain': chosen['abstain'],
               'metrics': metrics}
    write_json(output/'summary.json', summary)
    print(json.dumps({'threshold': chosen['abstain']['nli_threshold'],
                      'dev_em': metrics['overall']['exact_match'],
                      'false_abstention_rate': metrics['false_abstention_rate']}))


if __name__ == '__main__':
    main()
