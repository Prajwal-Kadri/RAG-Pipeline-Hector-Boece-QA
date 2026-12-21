import json
from pathlib import Path

import closed_book
from eval_generation import validate_run
from run_step3_baselines import compute_false_abstention_rate


ROOT = Path(__file__).resolve().parents[1]


def test_config_uses_required_llama_model():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    assert cfg["generation"]["model_name"] == "us.meta.llama3-1-8b-instruct-v1:0"
    assert cfg["corpus_dataset"] == "KarthikPk-04/hector-boece-corpus"


def test_closed_book_schema_and_false_abstention(tmp_path: Path, monkeypatch):
    questions = [
        {"id": "q_001", "type": "factoid", "question": "When was Boece granted a pension?", "title": ["X"], "answers": {"text": ["1529"]}},
        {"id": "q_002", "type": "factoid", "question": "Who printed Lives?", "title": ["Y"], "answers": {"text": ["Badius"]}},
        {"id": "q_003", "type": "unanswerable", "question": "What did he eat?", "title": ["Z"], "answers": {"text": [""]}},
    ]
    q_path = tmp_path / "q.jsonl"
    q_path.write_text("\n".join(json.dumps(r) for r in questions) + "\n", encoding="utf-8")
    out_path = tmp_path / "closed_book.jsonl"

    responses = iter([
        '{"answer_candidate": "1529"}',
        '{"answer_candidate": "unanswerable"}',
        '{"answer_candidate": "unanswerable"}',
    ])
    monkeypatch.setattr(closed_book, "call_llm", lambda prompt, **kwargs: next(responses))

    closed_book.run_closed_book(q_path, ROOT / "config.json", out_path)
    run_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert validate_run(questions, run_rows) == []
    assert all(row["context_titles"] == [] for row in run_rows)
    assert all(row["answers"][0]["sources"] == [] for row in run_rows)
    assert compute_false_abstention_rate(questions, run_rows) == 0.5
