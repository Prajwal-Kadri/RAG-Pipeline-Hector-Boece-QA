"""Context re-rankers.

Input: the RRF pool (pool_k chunks of {"title", "text"}). Return all of them,
reordered best first; pipeline.py keeps the top top_k_contexts. Extra keys
(e.g. "score") are fine. Load each model once, not per question.
"""

from __future__ import annotations
import os
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
from functools import cache, lru_cache

@cache
def get_bi_encoder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=str(DEVICE))
@cache
def get_cross_encoder(model_name: str) -> CrossEncoder:
    return CrossEncoder(model_name, device=str(DEVICE))

#ranked = bi_encoder_rerank(question, pool, config["bi_encoder"]["model_name"])
def bi_encoder_rerank(question: str, contexts: list[dict], model_name: str) -> list[dict]:
    """Sort by cosine similarity of question and chunk embeddings."""
    model = get_bi_encoder(model_name)
    question_embedding = model.encode(question, convert_to_tensor=True, normalize_embeddings=True, device=DEVICE) #(D,)
    context_embeddings = model.encode([chunk['text'] for chunk in contexts], convert_to_tensor=True, normalize_embeddings=True, device=DEVICE)#(N,D)
    scores = (context_embeddings @ question_embedding.T).cpu().numpy() #(N,)
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    return [dict(contexts[i],score = float(score)) for i, score in ranked]


def cross_encoder_rerank(question: str, contexts: list[dict], model_name: str) -> list[dict]:
    """Sort by cross-encoder relevance score of each (question, chunk) pair."""
    model = get_cross_encoder(model_name)
    pairs = [(question, chunk['text']) for chunk in contexts]
    with torch.inference_mode():
        scores = model.predict(pairs, batch_size=8)
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    return [dict(contexts[i],score = float(score)) for i, score in ranked]


@cache
def get_nli_model(model_name: str) -> CrossEncoder:
    cache_dir = os.environ.get("HW4_NLI_CACHE")
    if not cache_dir and os.path.isdir("/tmp/hw4_nli_cache"):
        cache_dir = "/tmp/hw4_nli_cache"
    kwargs = {"cache_folder": cache_dir} if cache_dir else {}
    return CrossEncoder(model_name, device=str(DEVICE), **kwargs)


@lru_cache(maxsize=4096)
def nli_entailment_score(premise: str, hypothesis: str, model_name: str) -> float:
    model = get_nli_model(model_name)
    with torch.inference_mode():
        logits = model.predict([(premise, hypothesis)], batch_size=1)
    probs = torch.softmax(torch.tensor(logits[0], dtype=torch.float32), dim=-1)
    id2label = model.model.config.id2label
    entail_idx = 1
    for idx, label in id2label.items():
        if "entail" in str(label).lower():
            entail_idx = int(idx)
            break
    return float(probs[entail_idx].item())
