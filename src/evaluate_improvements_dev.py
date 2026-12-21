"""Independent dev ablations for sentence windows and extract-and-assemble generation."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

from answer_assembly import generate_assembled_candidates, plan_requirements
from answer_rerank import numsources_rerank
from context_rerank import cross_encoder_rerank
from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from generate import generate_candidates
from llm_client import get_gateway_client
from sentence_windows import build_sentence_index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--rrf-run", type=Path, default=Path("runs/dev/rrf.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/parser_fix/dev/baseline_rag.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/improvements"))
    parser.add_argument("--embedding-cache-dir", type=Path, help="Optional revision-checked sentence embedding cache")
    parser.add_argument("--limit", type=int, help="Run a resumable smoke prefix before evaluating the complete split")
    args = parser.parse_args()
    if args.questions.name != "questions_dev.jsonl":
        raise ValueError("These experiments are dev-only; never tune on test")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config = json.loads(args.config.read_text())
    if config["baseline_rag"]["context_reranker"] != "cross" or config["baseline_rag"]["answer_reranker"] != "numsources":
        raise ValueError("This comparison expects the recorded cross/p1/numsources baseline")
    config["sentence_windows"] = {"target_words": 100, "overlap_units": 1,
                                  "neighbor_units": 1, "context_word_budget": 1000,
                                  **config.get("sentence_windows", {})}
    config["answer_assembly"] = {"max_requirements": 4, "max_candidates": 5, "max_answer_words": 140,
                                 **config.get("answer_assembly", {})}
    gold, baseline = load_jsonl(args.questions), load_jsonl(args.baseline)
    errors = validate_run(gold, baseline)
    if errors:
        raise ValueError("Invalid comparison baseline: " + "; ".join(errors))
    if [(r["id"], r["question"]) for r in gold] != [(r["id"], r["question"]) for r in baseline]:
        raise ValueError("Baseline differs from fixed dev question order")
    files = [args.config, args.questions, args.corpus, args.rrf_run, args.baseline]
    files.extend(Path("src") / name for name in (
        "sentence_windows.py", "answer_assembly.py", "evaluate_improvements_dev.py",
        "generate.py", "context_rerank.py", "answer_rerank.py", "prompts.py", "llm_client.py", "retrieve_rrf.py"))
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text()) != inputs:
        raise ValueError("Experiment inputs or code changed; use a fresh --out-dir")
    write_json(manifest, inputs)
    write_json(args.out_dir / "config.json", config)
    directory = args.out_dir / "dev"
    directory.mkdir(exist_ok=True)
    modes = ("improve_1", "improve_2", "combined_improvements")
    checkpoints, records = {}, {}
    allowed = [(r["id"], r["question"]) for r in baseline]
    for mode in modes:
        checkpoints[mode] = directory / f"{mode}.checkpoint.jsonl"
        rows = load_jsonl(checkpoints[mode]) if checkpoints[mode].exists() else []
        if [(r["prediction"]["id"], r["prediction"]["question"]) for r in rows] != allowed[:len(rows)]:
            raise ValueError(f"Invalid checkpoint order for {mode}")
        records[mode] = {r["prediction"]["id"]: r for r in rows}
    plans_path = directory / "requirement_plans.jsonl"
    plans = {r["id"]: r["plan"] for r in load_jsonl(plans_path)} if plans_path.exists() else {}
    count = min(len(baseline), args.limit or len(baseline))
    window_index = None
    if any(r["id"] not in records["improve_1"] for r in baseline[:count]):
        started = perf_counter()
        window_index = build_sentence_index(load_jsonl(args.corpus), config, args.embedding_cache_dir)
        write_json(args.out_dir / "index_summary.json", {
            "articles": len(window_index.articles), "sentence_windows": len(window_index.chunks),
            "units": sum(len(units) for units in window_index.units),
            "build_seconds": perf_counter() - started})
        print(f"Sentence index ready: {len(window_index.chunks)} windows", flush=True)
    pools = {row["id"]: row["contexts"] for row in load_jsonl(args.rrf_run)}
    generation = config["generation"]
    llm_kwargs = {key: generation[key] for key in ("model_name", "temperature", "seed") if key in generation}
    client = get_gateway_client()
    original_create = client.chat.completions.create
    current_id, phase = None, None
    def logged_create(*positional, **kwargs):
        record = {"time": datetime.now(timezone.utc).isoformat(), "id": current_id,
                  "phase": phase, "requested_model": kwargs.get("model")}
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
        for position, row in enumerate(baseline[:count], 1):
            current_id, question = row["id"], row["question"]
            if all(current_id in records[mode] for mode in modes):
                continue
            base_contexts = cross_encoder_rerank(question, pools[current_id], config["cross_encoder"]["model_name"])[:generation["top_k_contexts"]]
            if [c["title"] for c in base_contexts] != row["context_titles"]:
                raise ValueError("Reconstructed baseline contexts differ")
            if current_id in records["improve_1"]:
                window_contexts = records["improve_1"][current_id]["trace"]["contexts"]
                ranked = records["improve_1"][current_id]["trace"]["ranked_pool"]
            else:
                window_contexts, ranked = window_index.retrieve(question)
                if sum(len(c["text"].split()) for c in window_contexts) > config["sentence_windows"]["context_word_budget"]:
                    raise ValueError("Sentence-window evidence budget exceeded")
            for mode in modes:
                if current_id in records[mode]:
                    continue
                started = perf_counter()
                contexts = base_contexts if mode == "improve_2" else window_contexts
                if mode == "improve_1":
                    phase = mode
                    model_contexts = [{k: c[k] for k in ("chunk_id", "title", "text", "score") if k in c} for c in contexts]
                    answers = generate_candidates(question, model_contexts, config["baseline_rag"]["prompt"],
                                                  num_candidates=generation["num_candidates"], **llm_kwargs)
                    answers = numsources_rerank(answers, question, model_contexts)
                    trace = {"contexts": contexts, "ranked_pool": ranked}
                else:
                    settings = config["answer_assembly"]
                    if current_id not in plans:
                        phase = "requirements"
                        plans[current_id] = plan_requirements(question, llm_kwargs, settings["max_requirements"])
                        with plans_path.open("a") as handle:
                            handle.write(json.dumps({"id": current_id, "question": question, "plan": plans[current_id]}) + "\n")
                    phase = mode
                    answers, trace = generate_assembled_candidates(question, contexts, plans[current_id], llm_kwargs,
                                                                   settings["max_candidates"], settings["max_answer_words"])
                    trace["contexts"] = contexts
                trace["elapsed_seconds"] = perf_counter() - started
                prediction = {"id": current_id, "question": question, "type": row["type"],
                              "answers": answers, "context_titles": [c["title"] for c in contexts]}
                record = {"prediction": prediction, "trace": trace}
                with checkpoints[mode].open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                records[mode][current_id] = record
                print(f"{mode}: question {current_id} ({position}/{len(baseline)}) completed", flush=True)
    finally:
        client.chat.completions.create = original_create
    if any(len(records[mode]) != len(gold) for mode in modes):
        print("Smoke checkpoints saved. Resume without --limit to complete all dev questions.", flush=True)
        return
    metrics = {"baseline_rag": write_run(directory / "baseline_rag.jsonl", gold, baseline)}
    for mode in modes:
        predictions = [records[mode][row["id"]]["prediction"] for row in baseline]
        metrics[mode] = write_run(directory / f"{mode}.jsonl", gold, predictions)
    write_json(args.out_dir / "dev_metrics.json", metrics)
    api = load_jsonl(args.out_dir / "api_usage.jsonl")
    successful = [row for row in api if row["ok"]]
    write_json(args.out_dir / "execution_summary.json", {
        "api_calls": len(api), "api_failures": len(api) - len(successful),
        "calls_by_phase": dict(Counter(row["phase"] for row in api)),
        "tokens": {key: sum((row.get("usage") or {}).get(key, 0) or 0 for row in successful)
                   for key in ("prompt_tokens", "completion_tokens", "total_tokens")}})
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
