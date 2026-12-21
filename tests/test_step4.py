import json
from pathlib import Path
import pytest

import answer_rerank
import prompts
from eval_generation import validate_run

ROOT = Path(__file__).resolve().parents[1]


def test_prompt_numbered_format():
    contexts = [
        {"title": "Hector Boece", "text": "Boece was born in Dundee."},
        {"title": "Panbride", "text": "David II conferred the barony."},
    ]
    out = prompts.prompt_numbered("Where was Boece born?", contexts)
    assert "[1] Title: Hector Boece" in out
    assert "[2] Title: Panbride" in out
    assert "Where was Boece born?" in out


def test_apply_abstention_checks_entailment_and_agreement(monkeypatch):
    import sys
    import types

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    contexts = [{"title": "Doc A", "text": "Boece was born around 1465."}]
    candidates = [
        {"answer_candidate": "June 3", "sources": ["Doc A"]},
        {"answer_candidate": "June 3", "sources": ["Doc A"]},
        {"answer_candidate": "May 1", "sources": ["Doc A"]},
        {"answer_candidate": "unanswerable", "sources": []},
        {"answer_candidate": "unanswerable", "sources": []},
    ]

    fake_cr = types.ModuleType("context_rerank")
    fake_cr.nli_entailment_score = lambda p, h, m: 0.05
    monkeypatch.setitem(sys.modules, "context_rerank", fake_cr)

    out = answer_rerank.apply_abstention(candidates, "Exact birth day?", contexts, cfg)
    assert out[0] == {"answer_candidate": "unanswerable", "sources": []}

    fake_cr.nli_entailment_score = lambda p, h, m: 0.9
    out_keep = answer_rerank.apply_abstention(candidates, "Birth year?", contexts, cfg)
    assert out_keep[0]["answer_candidate"] == "June 3"


def test_filter_and_attribute_citations(monkeypatch):
    import sys
    import types

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    contexts = [
        {"title": "Doc A", "text": "Hector Boece was granted £50 Scots."},
        {"title": "Doc B", "text": "Nothing relevant here."},
    ]
    candidates = [
        {"answer_candidate": "£50 Scots", "sources": ["1", "2", "Hallucinated Doc"]},
    ]

    fake_cr = types.ModuleType("context_rerank")
    fake_cr.nli_entailment_score = lambda p, h, m: 0.05
    monkeypatch.setitem(sys.modules, "context_rerank", fake_cr)

    out = answer_rerank.filter_and_attribute_citations(candidates, "How much?", contexts, cfg)
    assert out[0]["sources"] == ["Doc A"]


def test_multihop_retrieve_merges_hops(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("rank_bm25")
    import context_rerank
    import llm_client
    import retrieve_rrf

    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    hop1_chunks = [
        {"chunk_id": "1", "title": "Doc A", "text": "Badius printed Boece.", "score": 0.9},
        {"chunk_id": "2", "title": "Doc X", "text": "Unrelated.", "score": 0.1},
    ]
    hop2_chunks = [
        {"chunk_id": "1", "title": "Doc A", "text": "Badius printed Boece.", "score": 0.5},
        {"chunk_id": "3", "title": "Doc B", "text": "Conrad fled to Geneva.", "score": 0.95},
    ]

    calls = []

    def fake_rrf(question, retriever, config):
        calls.append(question)
        return hop1_chunks if len(calls) == 1 else hop2_chunks

    monkeypatch.setattr(retrieve_rrf, "rrf_retrieve", fake_rrf)
    monkeypatch.setattr(context_rerank, "cross_encoder_rerank", lambda q, c, m: c)
    monkeypatch.setattr(llm_client, "call_llm", lambda p, **kw: "Jodocus Badius son Conrad")

    merged, hop1_top = retrieve_rrf.multihop_retrieve("Why did Conrad flee?", None, cfg, {"model_name": "m", "temperature": 0.0})
    assert [c["chunk_id"] for c in merged] == ["1", "2", "3"]
    assert len(hop1_top) == 2
    assert calls == ["Why did Conrad flee?", "Jodocus Badius son Conrad"]


def test_run_step4_pipeline_schema(tmp_path: Path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    pytest.importorskip("rank_bm25")
    import context_rerank
    import pipeline

    questions = [
        {"id": "q_001", "type": "multi_hop", "question": "Q1?", "title": ["Doc A", "Doc B"], "answers": {"text": ["Geneva"]}},
    ]
    q_path = tmp_path / "q.jsonl"
    q_path.write_text(json.dumps(questions[0]) + "\n", encoding="utf-8")
    out_path = tmp_path / "out.jsonl"

    monkeypatch.setattr(
        pipeline,
        "multihop_retrieve",
        lambda q, r, c, kw: (
            [{"chunk_id": "1", "title": "Doc A", "text": "Badius"}, {"chunk_id": "2", "title": "Doc B", "text": "Geneva"}],
            [{"chunk_id": "1", "title": "Doc A", "text": "Badius"}],
        ),
    )
    monkeypatch.setattr(pipeline, "cross_encoder_rerank", lambda q, p, m: p)
    monkeypatch.setattr(
        pipeline,
        "generate_candidates",
        lambda q, ctx, pid, num_candidates=5, **kw: [{"answer_candidate": "Geneva", "sources": ["2"]}] * num_candidates,
    )
    monkeypatch.setattr(context_rerank, "nli_entailment_score", lambda p, h, m: 0.9)

    pipeline.run_step4_pipeline(
        questions_path=q_path,
        config_path=ROOT / "config.json",
        out_path=out_path,
        retriever=object(),
        use_multihop=True,
        use_abstain=True,
        use_cite=True,
    )
    run_rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert validate_run(questions, run_rows) == []
    assert run_rows[0]["answers"][0]["sources"] == ["Doc B"]
    assert run_rows[0]["context_titles"] == ["Doc A", "Doc A", "Doc B"]
