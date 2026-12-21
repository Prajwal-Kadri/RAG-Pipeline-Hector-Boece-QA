import json
from pathlib import Path
from fastapi.testclient import TestClient

import app as app_module

ROOT = Path(__file__).resolve().parents[1]


def _setup_mock_state(monkeypatch, answer_fn, gateway_key="dummy-key"):
    # Keep credential tests independent of the user's real ignored .env file.
    monkeypatch.setattr(app_module, "_load_env_fallback", lambda name: gateway_key or None)
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    monkeypatch.setitem(app_module._STATE, "ready", True)
    monkeypatch.setitem(app_module._STATE, "config", cfg)
    monkeypatch.setitem(app_module._STATE, "retriever", object())
    monkeypatch.setitem(app_module._STATE, "valid_titles", {"Hector Boece", "Jodocus Badius"})
    monkeypatch.setitem(app_module._STATE, "corpus_docs", 2)
    monkeypatch.setitem(app_module._STATE, "answer_fn", answer_fn)
    if gateway_key:
        monkeypatch.setenv("CMU_AI_GATEWAY_API_KEY", gateway_key)
    else:
        monkeypatch.delenv("CMU_AI_GATEWAY_API_KEY", raising=False)
        monkeypatch.setattr(app_module, "_load_env_fallback", lambda _k: "")


def test_ui_and_health(monkeypatch):
    _setup_mock_state(monkeypatch, lambda **kw: ([{"answer_candidate": "Dundee", "sources": ["Hector Boece"]}], []))
    client = TestClient(app_module.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Hector Boece QA" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["ready"] is True
    assert r_health.json()["corpus_docs"] == 2
    assert r_health.json()["has_gateway_key"] is True


def test_answer_edge_cases(monkeypatch):
    _setup_mock_state(
        monkeypatch,
        lambda **kw: (
            [{"answer_candidate": "1527", "sources": ["Hector Boece", "Fake Title", "Hector Boece"]}],
            [],
        ),
    )
    client = TestClient(app_module.app)

    r_empty = client.get("/answer", params={"question": "   "})
    assert r_empty.status_code == 200
    assert r_empty.json() == {"answer_candidate": "unanswerable", "sources": []}

    r_missing = client.get("/answer")
    assert r_missing.status_code == 200
    assert r_missing.json() == {"answer_candidate": "unanswerable", "sources": []}

    r_ok = client.get("/answer", params={"question": "When was Scotorum Historia published?"})
    assert r_ok.status_code == 200
    assert r_ok.json() == {"answer_candidate": "1527", "sources": ["Hector Boece"]}


def test_answer_unanswerable_and_missing_key(monkeypatch):
    _setup_mock_state(
        monkeypatch,
        lambda **kw: ([{"answer_candidate": "Unanswerable.", "sources": ["Hector Boece"]}], []),
    )
    client = TestClient(app_module.app)
    r = client.get("/answer", params={"question": "What did Boece eat for breakfast?"})
    assert r.status_code == 200
    assert r.json() == {"answer_candidate": "unanswerable", "sources": []}

    _setup_mock_state(
        monkeypatch,
        lambda **kw: ([{"answer_candidate": "1527", "sources": ["Hector Boece"]}], []),
        gateway_key="",
    )
    r_503 = client.get("/answer", params={"question": "When was it published?"})
    assert r_503.status_code == 503
    assert "CMU_AI_GATEWAY_API_KEY" in r_503.json()["error"]


def test_answer_accepts_final_three_tuple_and_config_resolution(monkeypatch):
    from final_pipeline import resolve_final_config

    base_cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    resolved = resolve_final_config(base_cfg)
    assert resolved["final_engine"] == "robust"
    assert "sentence_windows" in resolved
    assert resolved["generation"]["temperature"] == 0

    legacy_resolved = resolve_final_config({**base_cfg, "final_engine": "legacy"})
    assert "sentence_windows" in legacy_resolved
    assert "evidence_repair" in legacy_resolved
    assert "relation_repair" in legacy_resolved

    _setup_mock_state(
        monkeypatch,
        lambda **kw: (
            [{"answer_candidate": "bishopric of Orkney", "sources": ["Hector Boece", "Fake"]}],
            ["Hector Boece"],
            {"route": "role_chain"},
        ),
    )
    client = TestClient(app_module.app)
    r = client.get("/answer", params={"question": "What post was offered?"})
    assert r.status_code == 200
    assert r.json() == {"answer_candidate": "bishopric of Orkney", "sources": ["Hector Boece"]}


def test_final_pipeline_graceful_fallback_on_repair_format_error(monkeypatch):
    import answer_assembly
    import evidence_repair
    import final_pipeline
    import relation_repair
    import typed_repair
    from evidence_repair import RepairResponseError

    class DummyRetriever:
        def retrieve(self, _question):
            return ([{"chunk_id": "w0:0-1", "title": "Hector Boece", "text": "William Hay succeeded Boece.", "score": 1.0}], [])

    monkeypatch.setattr(answer_assembly, "plan_requirements", lambda q, kw, m: {"requirements": ["successor"]})
    monkeypatch.setattr(
        answer_assembly,
        "generate_assembled_candidates",
        lambda q, ctx, plan, kw, mc, mw: ([{"answer_candidate": "William Hay", "sources": ["Hector Boece"]}], {}),
    )
    monkeypatch.setattr(
        typed_repair,
        "repair_answer",
        lambda *a, **kw: ([{"answer_candidate": "William Hay", "sources": ["Hector Boece"]}], ["Hector Boece"], {"evidence": []}),
    )

    def _boom(*_a, **_kw):
        raise RepairResponseError("Invalid role plan")

    monkeypatch.setattr(relation_repair, "repair_answer", _boom)
    legacy_cfg = {**json.loads((ROOT / "config.json").read_text(encoding="utf-8")), "final_engine": "legacy"}
    answers, _titles, trace = final_pipeline.answer_final_question(
        "Who succeeded Boece?",
        legacy_cfg,
        DummyRetriever(),
        valid_titles={"Hector Boece"},
    )
    assert answers == [{"answer_candidate": "William Hay", "sources": ["Hector Boece"]}]
    assert trace["relation_stop_reason"] == "relation_format_fallback"
