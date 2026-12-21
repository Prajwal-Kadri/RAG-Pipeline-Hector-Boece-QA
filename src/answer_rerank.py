"""Point-wise answer re-ranking. Each function returns the candidates sorted
best first, breaking ties deterministically (stable sort). contexts are the
chunks the generator saw, not a candidate's "sources"."""

from __future__ import annotations

from llm_client import score_sequence_likelihood
from metrics import normalize_answer

def likelihood_rerank(
    candidates: list[dict],
    question: str,
    contexts: list[dict],
    prompt: str,
    length_normalize: bool = True,
    model_name: str | None = None,
) -> list[dict]:
    """Sort by score_sequence_likelihood(prompt, answer_candidate,
    length_normalize, model_name=model_name), highest first. model_name is
    config["answer_rerank"]["likelihood_model_name"], which may differ from
    the generation model."""
    return sorted(
        candidates,
        key=lambda c: score_sequence_likelihood(
            prompt, c["answer_candidate"], length_normalize, model_name=model_name
        ),
        reverse=True,
    )
    # raise NotImplementedError


def numsources_rerank(candidates: list[dict], question: str, contexts: list[dict]) -> list[dict]:
    """Sort by how many contexts contain the candidate (both normalized with
    metrics.normalize_answer), highest first. "unanswerable" or empty counts 0.
    You may use question-word overlap to break ties; say so in the report."""
    normalized_contexts = [
        normalize_answer(context["text"])
        for context in contexts
    ]
    scores = []
    for candidate in candidates:
        normalized_candidate = normalize_answer(candidate["answer_candidate"])
        if normalized_candidate == "unanswerable" or not normalized_candidate:
            scores.append(0)
        else:
            count = sum(
                1 for context in normalized_contexts
                if normalized_candidate in context
            )
            scores.append(count)
    return sorted(
        candidates,
        key=lambda c: scores[candidates.index(c)],
        reverse=True,
    )


def abstention_features(candidates: list[dict], question: str, contexts: list[dict], config: dict) -> dict:
    """Inference-only confidence signals; no question type or gold evidence."""
    from context_rerank import nli_entailment_score

    if not candidates or normalize_answer(candidates[0]["answer_candidate"]) in ("", "unanswerable"):
        return {"already_abstained": True, "max_entailment": 0.0, "agreement": 0.0, "unanswerable_votes": len(candidates)}
    top = candidates[0]
    norm_top = normalize_answer(top["answer_candidate"])
    abstain_cfg = config.get("abstain", {})
    nli_model = abstain_cfg.get("nli_model_name", "cross-encoder/nli-deberta-v3-small")
    unans_votes = sum(
        1 for c in candidates if normalize_answer(c["answer_candidate"]) in ("", "unanswerable")
    )
    non_unans = [c for c in candidates if normalize_answer(c["answer_candidate"]) not in ("", "unanswerable")]
    top_words = set(norm_top.split())
    agree_count = 0
    for candidate in non_unans:
        normalized = normalize_answer(candidate["answer_candidate"])
        words = set(normalized.split())
        union = top_words | words
        if (normalized == norm_top or normalized in norm_top or norm_top in normalized
                or (union and len(top_words & words) / len(union) >= 0.5)):
            agree_count += 1
    agreement = agree_count / len(non_unans) if non_unans else 0.0

    hypothesis = f"The answer to the question '{question}' is {top['answer_candidate']}."
    alternative = f"{question} {top['answer_candidate']}."
    entail_scores = []
    for context in contexts:
        score = nli_entailment_score(context["text"], hypothesis, nli_model)
        if score < 0.5:
            score = max(score, nli_entailment_score(context["text"], alternative, nli_model))
        entail_scores.append(score)
    return {
        "already_abstained": False,
        "max_entailment": max(entail_scores, default=0.0),
        "agreement": agreement,
        "unanswerable_votes": unans_votes,
        "grounded": any(norm_top in normalize_answer(c["text"]) for c in contexts),
    }


def should_abstain(features: dict, config: dict) -> bool:
    abstain_cfg = config.get("abstain", {})
    return (
        features["already_abstained"]
        or (features["unanswerable_votes"] >= int(abstain_cfg.get("max_unanswerable_votes", 3))
            and not features.get("grounded", False))
        or features["agreement"] < float(abstain_cfg.get("min_agreement", 0.4))
        or features["max_entailment"] < float(abstain_cfg.get("nli_threshold", 0.35))
    )


def apply_abstention(candidates: list[dict], question: str, contexts: list[dict], config: dict) -> list[dict]:
    if not candidates:
        return [{"answer_candidate": "unanswerable", "sources": []}]
    features = abstention_features(candidates, question, contexts, config)
    if should_abstain(features, config):
        return [{"answer_candidate": "unanswerable", "sources": []}] + candidates[:-1]
    return candidates


def _resolve_source_titles(raw_sources: list[str], contexts: list[dict]) -> list[str]:
    valid_titles = {c["title"] for c in contexts}
    resolved = []
    for item in raw_sources:
        cleaned = item.strip().strip("[]").strip()
        if cleaned.lower().startswith("source "):
            cleaned = cleaned[7:].strip()
        if cleaned.isdigit():
            idx = int(cleaned) - 1
            if 0 <= idx < len(contexts):
                title = contexts[idx]["title"]
                if title not in resolved:
                    resolved.append(title)
        elif cleaned in valid_titles and cleaned not in resolved:
            resolved.append(cleaned)
    return resolved


def filter_and_attribute_citations(
    candidates: list[dict], question: str, contexts: list[dict], config: dict
) -> list[dict]:
    from context_rerank import nli_entailment_score

    cite_cfg = config.get("cite", {})
    nli_model = cite_cfg.get("nli_model_name", "cross-encoder/nli-deberta-v3-small")
    nli_threshold = float(cite_cfg.get("nli_threshold", 0.25))
    top_only = bool(cite_cfg.get("top_only", False))

    updated = []
    for index, candidate in enumerate(candidates):
        if top_only and index > 0:
            updated.append(candidate)
            continue
        ans = candidate["answer_candidate"]
        norm_ans = normalize_answer(ans)
        if not norm_ans or norm_ans == "unanswerable":
            updated.append({"answer_candidate": "unanswerable", "sources": []})
            continue

        mapped_titles = _resolve_source_titles(candidate.get("sources", []), contexts)
        hypothesis = f"The answer to the question '{question}' is {ans}."

        supported_titles = []
        for title in mapped_titles:
            title_chunks = [c for c in contexts if c["title"] == title]
            has_span = any(norm_ans in normalize_answer(c["text"]) for c in title_chunks)
            if has_span:
                supported_titles.append(title)
            else:
                best_nli = max(
                    (nli_entailment_score(c["text"], hypothesis, nli_model) for c in title_chunks),
                    default=0.0,
                )
                if best_nli >= nli_threshold:
                    supported_titles.append(title)

        question_terms = {word for word in normalize_answer(question).split() if len(word) >= 4}
        for context in contexts:
            if (context["title"] not in supported_titles
                    and norm_ans in normalize_answer(context["text"])
                    and len(question_terms & set(normalize_answer(context["text"]).split())) >= 2):
                supported_titles.append(context["title"])
        if not supported_titles:
            for c in contexts:
                if norm_ans in normalize_answer(c["text"]) and c["title"] not in supported_titles:
                    supported_titles.append(c["title"])
        if not supported_titles and contexts:
            scored = sorted(
                ((nli_entailment_score(c["text"], hypothesis, nli_model), c["title"]) for c in contexts),
                key=lambda x: x[0],
                reverse=True,
            )
            if scored and scored[0][0] >= nli_threshold:
                supported_titles.append(scored[0][1])

        updated.append({"answer_candidate": ans, "sources": supported_titles})
    return updated
