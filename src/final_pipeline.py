"""Bounded runtime QA entry point, with explicit legacy reproduction mode."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

FINAL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.json"

FINAL_STAGE_DEFAULTS = {
    "sentence_windows": {
        "target_words": 100,
        "overlap_units": 1,
        "neighbor_units": 1,
        "context_word_budget": 1000,
    },
    "answer_assembly": {
        "max_requirements": 4,
        "max_candidates": 5,
        "max_answer_words": 140,
    },
    "evidence_repair": {
        "max_model_calls": 8,
        "max_seconds": 50,
        "max_search_rounds": 2,
        "max_evidence_words": 2000,
        "version": "typed",
    },
    "relation_repair": {
        "max_model_calls": 8,
        "max_seconds": 50,
        "max_searches": 3,
        "max_reads": 3,
        "working_words": 2000,
        "observed_words": 6000,
    },
}


def resolve_final_config(base_config: dict | None = None) -> dict:
    """Load ordinary runtime settings, never an evaluation-run configuration."""
    if base_config is None and FINAL_CONFIG_PATH.is_file():
        base_config = json.loads(FINAL_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = deepcopy(base_config or {})
    cfg.setdefault("final_engine", "robust")
    if cfg["final_engine"] not in ("robust", "legacy"):
        raise ValueError("final_engine must be robust or legacy")
    for key, defaults in FINAL_STAGE_DEFAULTS.items():
        if cfg["final_engine"] != "legacy" and key in ("evidence_repair", "relation_repair"):
            continue
        merged = dict(defaults)
        merged.update(cfg.get(key) or {})
        cfg[key] = merged
    if cfg["final_engine"] == "robust":
        cfg.setdefault("generation", {})["temperature"] = 0
    return cfg


def _is_unanswerable(candidate: dict | None) -> bool:
    if not candidate:
        return True
    return str(candidate.get("answer_candidate", "")).strip().casefold() == "unanswerable"


def _forced_non_abstain_answer(
    question: str,
    window_contexts: list[dict],
    seed_answers: list[dict],
    config: dict,
) -> list[dict]:
    """Provide the best grounded non-abstaining answer when abstention is disabled."""
    from generate import generate_candidates
    from answer_rerank import numsources_rerank
    usable = [c for c in seed_answers if not _is_unanswerable(c)]
    if usable:
        return usable
    generation = config["generation"]
    llm_kwargs = {k: generation[k] for k in ("model_name", "temperature", "seed") if k in generation}
    model_contexts = [{k: c[k] for k in ("chunk_id", "title", "text", "score") if k in c} for c in window_contexts]
    candidates = generate_candidates(
        question,
        model_contexts,
        config["baseline_rag"]["prompt"],
        num_candidates=min(3, int(generation.get("num_candidates", 5))),
        **llm_kwargs,
    )
    reranked = numsources_rerank(candidates, question, model_contexts)
    usable = [c for c in reranked if not _is_unanswerable(c)]
    if usable:
        return usable
    if window_contexts:
        lead = window_contexts[0]["text"].split("\n", 1)[0].strip()
        snippet = " ".join(lead.split()[:35])
        if snippet:
            return [{"answer_candidate": snippet, "sources": [window_contexts[0]["title"]]}]
    return [{"answer_candidate": "unknown", "sources": []}]


def _answer_legacy_question(
    question: str,
    config: dict,
    retriever,
    valid_titles: set[str] | None = None,
    use_multihop: bool = True,
    use_abstain: bool = True,
    use_cite: bool = True,
    total_budget_seconds: float = 52.0,
    log_fn=None,
) -> tuple[list[dict], list[str], dict]:
    """Run sentence-window retrieval, requirement assembly, typed repair, and role-chain repair."""
    from answer_assembly import generate_assembled_candidates, plan_requirements
    from evidence_repair import RepairBudget, RepairResponseError, gateway_model
    from relation_repair import repair_answer as relation_repair_answer
    from typed_repair import repair_answer as typed_repair_answer
    started = perf_counter()
    effective = resolve_final_config(config)
    if not use_multihop:
        effective["evidence_repair"]["max_search_rounds"] = 0
        effective["relation_repair"]["max_searches"] = 0
        effective["relation_repair"]["max_reads"] = 0

    generation = effective["generation"]
    llm_kwargs = {k: generation[k] for k in ("model_name", "temperature", "seed") if k in generation}
    assembly_cfg = effective["answer_assembly"]

    window_contexts, _ = retriever.retrieve(question)
    plan = plan_requirements(question, llm_kwargs, assembly_cfg["max_requirements"])
    seed_answers, seed_trace = generate_assembled_candidates(
        question,
        window_contexts,
        plan,
        llm_kwargs,
        assembly_cfg["max_candidates"],
        assembly_cfg["max_answer_words"],
    )
    seed_trace["contexts"] = window_contexts

    typed_cfg = effective["evidence_repair"]
    typed_timeout = min(float(typed_cfg.get("max_seconds", 50)), max(5.0, total_budget_seconds * 0.55))
    typed_budget = RepairBudget(
        gateway_model(effective, log_fn),
        int(typed_cfg.get("max_model_calls", 8)),
        typed_timeout,
    )
    typed_answers, typed_titles, typed_trace = seed_answers, list(dict.fromkeys(c["title"] for c in window_contexts)), {
        "plan": plan,
        "evidence": [],
        "contexts": window_contexts,
        "stop_reason": "typed_format_fallback",
    }
    try:
        typed_answers, typed_titles, typed_trace = typed_repair_answer(
            question, seed_answers, seed_trace, retriever, effective, typed_budget
        )
    except RepairResponseError:
        pass

    rel_cfg = effective["relation_repair"]
    remaining = max(5.0, total_budget_seconds - (perf_counter() - started))
    rel_timeout = min(float(rel_cfg.get("max_seconds", 50)), remaining)
    rel_budget = RepairBudget(
        gateway_model(effective, log_fn),
        int(rel_cfg.get("max_model_calls", 8)),
        rel_timeout,
    )
    final_answers, final_titles, rel_trace = typed_answers, typed_titles, {
        "route": "fallback_typed",
        "stop_reason": "relation_format_fallback",
    }
    try:
        final_answers, final_titles, rel_trace = relation_repair_answer(
            question, typed_answers, typed_trace, retriever, effective, rel_budget
        )
    except RepairResponseError:
        pass

    if not use_abstain and _is_unanswerable(final_answers[0] if final_answers else None):
        final_answers = _forced_non_abstain_answer(question, window_contexts, seed_answers, effective)

    retrieved_titles = list(dict.fromkeys(c["title"] for c in window_contexts))
    if not use_cite:
        final_answers = [
            {
                "answer_candidate": cand["answer_candidate"],
                "sources": [] if _is_unanswerable(cand) else list(retrieved_titles),
            }
            for cand in final_answers
        ]
    elif valid_titles is not None:
        final_answers = [
            {
                "answer_candidate": cand["answer_candidate"],
                "sources": [] if _is_unanswerable(cand) else [t for t in cand.get("sources", []) if t in valid_titles],
            }
            for cand in final_answers
        ]

    titles = final_titles or typed_titles or retrieved_titles
    trace = {
        "seed_elapsed_seconds": typed_trace.get("elapsed_seconds", 0.0),
        "typed_stop_reason": typed_trace.get("stop_reason"),
        "relation_route": rel_trace.get("route"),
        "relation_stop_reason": rel_trace.get("stop_reason"),
        "total_elapsed_seconds": perf_counter() - started,
        "retrieved_titles": retrieved_titles,
    }
    return final_answers, titles, trace


def answer_final_question(
    question: str,
    config: dict,
    retriever,
    valid_titles: set[str] | None = None,
    use_multihop: bool = True,
    use_abstain: bool = True,
    use_cite: bool = True,
    total_budget_seconds: float = 52.0,
    log_fn=None,
) -> tuple[list[dict], list[str], dict]:
    """Use the bounded candidate-preserving engine; legacy is explicit opt-in."""
    effective = resolve_final_config(config)
    if effective["final_engine"] == "legacy":
        return _answer_legacy_question(question, effective, retriever, valid_titles,
                                       use_multihop, use_abstain, use_cite,
                                       total_budget_seconds, log_fn)
    from robust_pipeline import answer_robust_question
    return answer_robust_question(question, effective, retriever, valid_titles,
                                  use_multihop=use_multihop, use_abstain=use_abstain,
                                  use_cite=use_cite, total_budget_seconds=total_budget_seconds,
                                  log_fn=log_fn)
