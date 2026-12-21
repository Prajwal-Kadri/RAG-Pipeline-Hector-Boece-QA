"""Title-indexed overlapping sentence windows and bounded neighbor expansion."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import torch

from context_rerank import DEVICE, cross_encoder_rerank, get_bi_encoder
from rank_bm25 import BM25Okapi
from retrieve_rrf import rrf_rank, top_k


ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "rev", "vol", "no", "pp", "p", "ed", "eds", "ca", "cf", "etc", "vs", "e.g", "i.e", "fig", "pt"}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Conservative punctuation boundaries, retaining exact source offsets."""
    spans = []
    start = 0
    for match in re.finditer(r'''[.!?]["'”’\)\]]*(?=\s|$)''', text):
        punctuation = text[match.start()]
        prefix = text[max(start, match.start() - 32):match.start() + 1]
        token = re.search(r"([A-Za-z.]+)\.$", prefix) if punctuation == "." else None
        if punctuation == "." and (
            re.search(r"\b\d+[lsd]\.$", prefix, re.I)
            or (
                token
                and (
                    token.group(1).casefold() in ABBREVIATIONS
                    or re.fullmatch(r"[A-Z]", token.group(1))
                    or re.fullmatch(r"(?:[A-Z]\.)+[A-Z]?", token.group(1))
                )
            )
        ):
            continue
        left, right = start, match.end()
        while left < right and text[left].isspace():
            left += 1
        if left < right:
            spans.append((left, right))
        start = right
    while start < len(text) and text[start].isspace():
        start += 1
    end = len(text.rstrip())
    if start < end:
        spans.append((start, end))
    return spans


def bounded_units(text: str, max_words: int) -> list[tuple[int, int]]:
    """Split unusually long OCR sentences without dropping source words."""
    if max_words < 1:
        raise ValueError("max_words must be positive")
    result = []
    for start, end in sentence_spans(text):
        words = list(re.finditer(r"\S+", text[start:end]))
        for offset in range(0, len(words), max_words):
            group = words[offset:offset + max_words]
            result.append((start + group[0].start(), start + group[-1].end()))
    return result


def window_ranges(text: str, units: list[tuple[int, int]], target_words: int, overlap: int) -> list[tuple[int, int]]:
    if target_words < 1 or overlap < 0:
        raise ValueError("Invalid window size or overlap")
    result = []
    start = 0
    while start < len(units):
        end, count = start, 0
        while end < len(units):
            size = len(text[units[end][0]:units[end][1]].split())
            if end > start and count + size > target_words:
                break
            count += size
            end += 1
        result.append((start, end))
        if end == len(units):
            break
        start = max(start + 1, end - overlap)
    return result


def make_windows(articles: list[dict], target_words: int = 100, overlap: int = 1) -> tuple[list[dict], list[list[tuple[int, int]]]]:
    chunks, all_units = [], []
    for article_index, article in enumerate(articles):
        text = article["text"]
        units = bounded_units(text, target_words)
        all_units.append(units)
        for start, end in window_ranges(text, units, target_words, overlap):
            left, right = units[start][0], units[end - 1][1]
            chunks.append({"chunk_id": f"w{article_index}:{start}-{end}", "title": article["title"],
                           "text": text[left:right], "article_index": article_index,
                           "unit_start": start, "unit_end": end, "start_char": left, "end_char": right})
    return chunks, all_units


def select_contexts(ranked: list[dict], articles: list[dict], all_units: list[list[tuple[int, int]]],
                    max_contexts: int = 10, word_budget: int = 1000, neighbors: int = 1) -> list[dict]:
    """Merge intersecting windows, expanding neighbors only within the budget."""
    selected = []
    for chunk in ranked:
        article_index = chunk["article_index"]
        units = all_units[article_index]
        for expansion in dict.fromkeys((neighbors, 0)):
            start = max(0, chunk["unit_start"] - expansion)
            end = min(len(units), chunk["unit_end"] + expansion)
            overlaps = [i for i, old in enumerate(selected) if old["article_index"] == article_index
                        and start <= old["unit_end"] and end >= old["unit_start"]]
            if overlaps:
                start = min(start, *(selected[i]["unit_start"] for i in overlaps))
                end = max(end, *(selected[i]["unit_end"] for i in overlaps))
            left, right = units[start][0], units[end - 1][1]
            text = articles[article_index]["text"][left:right]
            others = [old for i, old in enumerate(selected) if i not in overlaps]
            if len(others) + 1 > max_contexts or sum(len(c["text"].split()) for c in others) + len(text.split()) > word_budget:
                continue
            merged = {**chunk, "chunk_id": f"w{article_index}:{start}-{end}", "text": text,
                      "unit_start": start, "unit_end": end, "start_char": left, "end_char": right}
            if "score" in chunk:
                merged["score"] = max([chunk["score"], *(selected[i]["score"] for i in overlaps)])
            insert_at = min(overlaps) if overlaps else len(others)
            others.insert(insert_at, merged)
            selected = others
            break
    return selected


def bm25_tokens(text: str) -> list[str]:
    """Lowercase, punctuation-stripped tokens for case/punctuation-insensitive BM25."""
    return re.findall(r"[^\W_]+", text.casefold())


@dataclass
class SentenceWindowIndex:
    articles: list[dict]
    chunks: list[dict]
    units: list[list[tuple[int, int]]]
    encoder: object
    vectors: object
    bm25: BM25Okapi
    config: dict

    def retrieve(self, question: str) -> tuple[list[dict], list[dict]]:
        k = self.config["rrf"]["candidate_k"]
        sparse_ids, _ = top_k(self.bm25.get_scores(bm25_tokens(question)), k)
        query = self.encoder.encode(question, convert_to_tensor=True, normalize_embeddings=True, device=DEVICE)
        dense_ids, _ = top_k((self.vectors @ query).cpu().numpy(), k)
        scores, ids = rrf_rank(self.config, sparse_ids, dense_ids)
        rerank_pool_k = max(40, int(self.config["rrf"]["pool_k"]))
        pool = [{**self.chunks[i], "score": scores[i]} for i in ids[:rerank_pool_k]]
        # Include titles in reranking as well as sparse and dense indexing.
        ranking_input = [{**c, "text": c["title"] + "\n" + c["text"]} for c in pool]
        ranked = cross_encoder_rerank(question, ranking_input, self.config["cross_encoder"]["model_name"])
        lookup = {c["chunk_id"]: c for c in pool}
        ranked = [{**lookup[c["chunk_id"]], "score": c["score"]} for c in ranked]
        settings = self.config.get("sentence_windows", {})
        contexts = select_contexts(ranked, self.articles, self.units,
                                   max_contexts=self.config["generation"]["top_k_contexts"],
                                   word_budget=settings.get("context_word_budget", 1000),
                                   neighbors=settings.get("neighbor_units", 1))
        return contexts, ranked


def build_sentence_index(articles: list[dict], config: dict, cache_dir: Path | None = None) -> SentenceWindowIndex:
    settings = config.get("sentence_windows", {})
    chunks, units = make_windows(articles, settings.get("target_words", 100), settings.get("overlap_units", 1))
    if not chunks:
        raise ValueError("Cannot index an empty document corpus")
    texts = [c["title"] + "\n" + c["text"] for c in chunks]
    encoder = get_bi_encoder(config["rrf"]["dense_model_name"])
    cache_path = None
    if cache_dir is not None:
        try:
            revision = encoder[0].auto_model.config._commit_hash
        except (AttributeError, TypeError, IndexError):
            revision = None
        if revision:
            payload = {"model": config["rrf"]["dense_model_name"], "revision": revision,
                       "max_seq_length": encoder.max_seq_length, "texts": texts}
            key = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
            cache_dir = Path(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = cache_dir / f"{key}.npy"
    vectors = None
    if cache_path is not None and cache_path.exists():
        array = np.load(cache_path, allow_pickle=False)
        if array.shape == (len(texts), encoder.get_sentence_embedding_dimension()) and np.isfinite(array).all():
            vectors = torch.from_numpy(array).to(DEVICE)
    if vectors is None:
        vectors = encoder.encode(texts, convert_to_tensor=True, normalize_embeddings=True, device=DEVICE)
        if cache_path is not None:
            temporary = cache_path.with_suffix(".tmp.npy")
            np.save(temporary, vectors.detach().cpu().numpy(), allow_pickle=False)
            temporary.replace(cache_path)
    return SentenceWindowIndex(articles, chunks, units, encoder, vectors,
                               BM25Okapi([bm25_tokens(text) for text in texts]), config)
