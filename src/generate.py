"""Answer candidate generation. Never pass gold context/title/answers to the LLM."""

from __future__ import annotations

from llm_client import call_llm
from prompts import PROMPT_REGISTRY
import json
import math

UNANSWERABLE = "unanswerable"


def parse_candidate_response(raw: str) -> list[dict]:
    """Read an array or consecutive JSON objects without hiding format errors."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        parsed = []
        position = 0
        while position < len(text):
            while position < len(text) and text[position].isspace():
                position += 1
            if position == len(text):
                break
            try:
                candidate, position = decoder.raw_decode(text, position)
            except json.JSONDecodeError as exc:
                raise ValueError("Could not parse generated answer candidates as JSON") from exc
            parsed.append(candidate)
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Expected a non-empty JSON array or consecutive candidate objects")
    for index, candidate in enumerate(parsed):
        if isinstance(candidate, dict):
            answer = candidate.get("answer_candidate")
            if (
                isinstance(answer, (int, float))
                and not isinstance(answer, bool)
                and (not isinstance(answer, float) or math.isfinite(answer))
            ):
                candidate["answer_candidate"] = str(answer)
            sources = candidate.get("sources")
            if isinstance(sources, list):
                candidate["sources"] = [str(source) if isinstance(source, int) and not isinstance(source, bool)
                                        else source for source in sources]
        if (
            not isinstance(candidate, dict)
            or not isinstance(candidate.get("answer_candidate"), str)
            or not isinstance(candidate.get("sources"), list)
            or not all(isinstance(title, str) for title in candidate["sources"])
        ):
            raise ValueError(f"Invalid generated answer candidate at index {index}")
    return parsed


def generate_candidates(
    question: str, contexts: list[dict], prompt_id: str, num_candidates: int = 5,
    pad_strategy: str = "abstain", **llm_kwargs
) -> list[dict]:
    """Return exactly num_candidates {"answer_candidate": str, "sources": [title, ...]}.

    - contexts: the top_k_contexts chunks after re-ranking.
    - llm_kwargs (model_name, temperature, seed): pass through to call_llm.
    - Request several answers in one call; pad a valid short response.
    - Retry a malformed response once, then raise instead of inventing abstentions.
    - Short answers; if unsupported, exactly "unanswerable" (lowercase, no
      punctuation) with sources [].
    - sources: distinct titles the model actually cited (map indices back to
      titles if you cite by number), not every context it saw.
    """
    if pad_strategy not in ("abstain", "repeat"):
        raise ValueError("Unknown candidate padding strategy")
    response = [None] * num_candidates
    call_kwargs = {**llm_kwargs}
    prompt_func = PROMPT_REGISTRY[prompt_id](question, contexts)
    for attempt in range(2):
        try:
            js = parse_candidate_response(call_llm(prompt_func, **call_kwargs))
            break
        except ValueError as exc:
            if attempt == 1:
                raise ValueError("Invalid generated answer response after two attempts") from exc
    for candidate in range(min(len(js), num_candidates)):
        a = js[candidate]["answer_candidate"]
        s = js[candidate]["sources"]
        s = list(dict.fromkeys(s))
        response[candidate] = {"answer_candidate": a, "sources": s}
        if not response[candidate]["answer_candidate"].strip() or not response[candidate]["sources"]:
            response[candidate] = {
                "answer_candidate": UNANSWERABLE,
                "sources": [],
            }
        if response[candidate]["answer_candidate"].strip().lower() == UNANSWERABLE:
            response[candidate] = {
                "answer_candidate": UNANSWERABLE,
                "sources": [],
            }
    valid_parsed = [candidate for candidate in response if candidate is not None]
    for candidate in range(num_candidates):
        if response[candidate] is None:
            if pad_strategy == "repeat" and valid_parsed:
                response[candidate] = {**valid_parsed[candidate % len(valid_parsed)],
                                       "sources": list(valid_parsed[candidate % len(valid_parsed)]["sources"])}
                continue
            response[candidate] = {
                "answer_candidate": UNANSWERABLE,
                "sources": [],
            }
    return response

