"""Evaluate a bounded search/read/finish retrieval controller on the fixed dev split."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from agentic_retrieval import answer_agentic_question
from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from llm_client import get_gateway_client
from retrieve_rrf import build_retriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/parser_fix/dev/baseline_rag.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/agentic_retrieval"))
    parser.add_argument("--limit", type=int, help="Stop at this many completed dev rows, then resume without --limit")
    args = parser.parse_args()
    if args.questions.name != "questions_dev.jsonl":
        raise ValueError("This experiment is dev-only; do not tune on test")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config = json.loads(args.config.read_text())
    config["agentic_retrieval"] = {
        "max_steps": 3, "max_searches": 3, "max_reads": 2,
        "observation_k": 4, "memory_chunks": 10, "read_k": 4,
        **config.get("agentic_retrieval", {}),
    }
    gold = load_jsonl(args.questions)
    baseline = load_jsonl(args.baseline)
    errors = validate_run(gold, baseline)
    if errors:
        raise ValueError("Invalid baseline: " + "; ".join(errors))
    if [(row["id"], row["question"]) for row in gold] != [(row["id"], row["question"]) for row in baseline]:
        raise ValueError("Baseline and fixed dev questions differ")
    files = [args.config, args.questions, args.corpus, args.baseline]
    files.extend(Path("src") / name for name in (
        "agentic_retrieval.py", "evaluate_agentic_dev.py", "generate.py", "retrieve_rrf.py",
        "context_rerank.py", "answer_rerank.py", "prompts.py", "llm_client.py"))
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise ValueError("Agent inputs or code changed; use a fresh --out-dir")
    write_json(manifest, inputs)
    write_json(args.out_dir / "config.json", config)
    directory = args.out_dir / "dev"
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "checkpoint.jsonl"
    completed = load_jsonl(checkpoint) if checkpoint.exists() else []
    if [(row["id"], row["question"]) for row in completed] != [(row["id"], row["question"]) for row in baseline[:len(completed)]]:
        raise ValueError("Checkpoint differs from the fixed dev question order")
    count = min(len(baseline), args.limit or len(baseline))
    if len(completed) < count:
        retriever = build_retriever(load_jsonl(args.corpus), config)
        client = get_gateway_client()
        original_create = client.chat.completions.create
        current_id = None
        def logged_create(*positional, **kwargs):
            prompt = kwargs.get("messages", [{}])[0].get("content", "")
            record = {"time": datetime.now(timezone.utc).isoformat(), "id": current_id,
                      "stage": "controller" if prompt.startswith("You control retrieval") else "answer",
                      "requested_model": kwargs.get("model")}
            try:
                response = original_create(*positional, **kwargs)
            except Exception as exc:
                record.update(ok=False, error_type=type(exc).__name__)
                with (args.out_dir / "api_usage.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                raise
            record.update(ok=True, response_model=response.model,
                          usage=response.usage.model_dump() if response.usage else None,
                          content=response.choices[0].message.content)
            with (args.out_dir / "api_usage.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            return response
        client.chat.completions.create = logged_create
        try:
            for row in baseline[len(completed):count]:
                current_id = row["id"]
                started = perf_counter()
                answers, titles, trace = answer_agentic_question(row["question"], retriever, config)
                trace.update(id=current_id, elapsed_seconds=perf_counter() - started)
                prediction = {"id": current_id, "question": row["question"], "type": row["type"],
                              "answers": answers, "context_titles": titles}
                with (directory / "traces.jsonl").open("a") as handle:
                    handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
                with checkpoint.open("a") as handle:
                    handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                completed.append(prediction)
                print(f"Agent answered {current_id}: {len(completed)}/{len(baseline)}, "
                      f"{trace['searches']} searches, {trace['reads']} reads, {trace['stop_reason']}", flush=True)
        finally:
            client.chat.completions.create = original_create
    if len(completed) != len(gold):
        print(f"Smoke checkpoint saved: {len(completed)}/{len(gold)}. Resume without --limit for full metrics.", flush=True)
        return
    metrics = write_run(directory / "agentic_retrieval.jsonl", gold, completed)
    comparison = {"baseline_rag": write_run(directory / "baseline_rag.jsonl", gold, baseline),
                  "agentic_retrieval": metrics}
    write_json(args.out_dir / "dev_metrics.json", comparison)
    traces = load_jsonl(directory / "traces.jsonl")
    actions = Counter(action.get("action", "invalid") for trace in traces for action in trace["actions"]
                      if not action.get("automatic_initial_search"))
    api = load_jsonl(args.out_dir / "api_usage.jsonl")
    successful = [record for record in api if record["ok"]]
    summary = {"questions": len(completed), "controller_actions": dict(actions),
               "stop_reasons": dict(Counter(trace["stop_reason"] for trace in traces)),
               "api_calls": len(api), "api_failures": len(api) - len(successful),
               "tokens": {key: sum((record.get("usage") or {}).get(key, 0) or 0 for record in successful)
                          for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "mean_question_seconds": sum(trace["elapsed_seconds"] for trace in traces) / len(traces),
               "max_question_seconds": max(trace["elapsed_seconds"] for trace in traces)}
    write_json(args.out_dir / "execution_summary.json", summary)
    print(json.dumps(comparison, indent=2), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
