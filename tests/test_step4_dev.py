from copy import deepcopy
import json
from pathlib import Path

import pytest

import evaluate_step4_dev


def test_dev_calibration_improves_abstention_without_rejecting_all_answerable_questions():
    config = json.loads((Path(__file__).resolve().parents[1] / 'config.json').read_text())
    gold = [
        {'id': '1', 'type': 'factoid', 'answers': {'text': ['Dundee']}, 'title': ['A']},
        {'id': '2', 'type': 'factoid', 'answers': {'text': ['forty-two']}, 'title': ['B']},
        {'id': '3', 'type': 'unanswerable', 'answers': {'text': ['']}, 'title': ['C']},
    ]
    rows = [
        {'id': g['id'], 'answers': [{'answer_candidate': answer, 'sources': []}]}
        for g, answer in zip(gold, ['Dundee', '9', '1465'])
    ]
    original_rows, original_config = deepcopy(rows), deepcopy(config)
    features = {
        str(i): {'already_abstained': False, 'max_entailment': score,
                 'agreement': 0.2, 'unanswerable_votes': 4}
        for i, score in enumerate([0.8, 0.2, 0.01], 1)
    }
    chosen, trials = evaluate_step4_dev.calibrate_abstention(gold, rows, features, config)
    result = evaluate_step4_dev.abstain_rows(rows, features, chosen)
    assert 0.01 < chosen['abstain']['nli_threshold'] <= 0.2
    assert result[0]['answers'][0]['answer_candidate'] == 'Dundee'
    assert result[1]['answers'][0]['answer_candidate'] == '9'
    assert result[2]['answers'][0]['answer_candidate'] == 'unanswerable'
    assert any(not trial['eligible'] for trial in trials)
    assert rows == original_rows
    assert config == original_config


def test_calibration_runner_rejects_test_split_before_loading_files(monkeypatch):
    monkeypatch.setattr('sys.argv', ['evaluate_step4_dev.py', '--questions', 'data/questions_test.jsonl'])
    with pytest.raises(ValueError, match='never calibrate on test'):
        evaluate_step4_dev.main()
