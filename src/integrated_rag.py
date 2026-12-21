"""Combine teammate multi-hop/ranking/citation changes with window assembly and repair."""

from __future__ import annotations

from time import perf_counter

from answer_assembly import generate_assembled_candidates, plan_requirements
from answer_rerank import abstention_features, filter_and_attribute_citations, should_abstain
from evidence_repair import repair_answer
from pipeline import rank_context_pool
from retrieve_rrf import multihop_retrieve
from sentence_windows import select_contexts


def answer_integrated_question(question: str, config: dict, index, plan: dict | None = None,
                               repair_budget=None) -> tuple[list[dict], list[str], dict]:
    """Question/corpus-only inference; the optional plan is a saved inference plan."""
    started = perf_counter()
    generation = config["generation"]
    llm_kwargs = {key: generation[key] for key in ("model_name", "temperature", "seed") if key in generation}
    pools = {}
    def window_pool(query, _index, _config):
        if query not in pools:
            pools[query] = index.retrieve(query)[1]
        return pools[query]
    pool, hop1 = multihop_retrieve(question, index, config, llm_kwargs, retrieve_fn=window_pool)
    ranked = rank_context_pool(question, pool, config, use_multihop=True, include_titles=True)
    window_config = config.get("sentence_windows", {})
    contexts = select_contexts(ranked, index.articles, index.units,
                               max_contexts=generation["top_k_contexts"],
                               word_budget=window_config.get("context_word_budget", 1000),
                               neighbors=window_config.get("neighbor_units", 1))
    assembly_config = config.get("answer_assembly", {})
    if plan is None:
        plan = plan_requirements(question, llm_kwargs, assembly_config.get("max_requirements", 4))
    initial, assembly_trace = generate_assembled_candidates(
        question, contexts, plan, llm_kwargs, assembly_config.get("max_candidates", 5),
        assembly_config.get("max_answer_words", 140))
    assembly_trace["contexts"] = contexts
    if callable(repair_budget):
        repair_budget = repair_budget()
    repaired, titles, repair_trace = repair_answer(question, initial, assembly_trace, index, config, repair_budget)
    # Reconstruct only observed repair evidence for post-hoc citation/NLI checks.
    observed = [{"chunk_id": item["id"], "title": item["title"], "text": item["text"]}
                for item in repair_trace["evidence"]]
    cited = filter_and_attribute_citations(repaired, question, observed, config)
    features = abstention_features(cited, question, observed, config)
    answers = [{"answer_candidate": "unanswerable", "sources": []}] if should_abstain(features, config) else cited
    trace = {"hop1_contexts": hop1, "retrieval_queries": list(pools), "ranked_pool": ranked,
             "assembly": assembly_trace, "initial_answers": initial, "repair": repair_trace,
             "repaired_answers": repaired, "cited_answers": cited, "abstention_features": features,
             "elapsed_seconds": perf_counter() - started}
    return answers, titles, trace
