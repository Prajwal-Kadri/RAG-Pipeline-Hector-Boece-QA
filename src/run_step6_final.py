"""Run Step 6 final system and leave-one-out ablations on dev and test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import write_json, write_run
from final_pipeline import answer_final_question, resolve_final_config
from sentence_windows import build_sentence_index

STEP6_MODES = (
    ("final", {"use_multihop": True, "use_abstain": True, "use_cite": True}),
    ("final_no_multihop", {"use_multihop": False, "use_abstain": True, "use_cite": True}),
    ("final_no_abstain", {"use_multihop": True, "use_abstain": False, "use_cite": True}),
    ("final_no_cite", {"use_multihop": True, "use_abstain": True, "use_cite": False}),
)


def run_split(
    split_name: str,
    questions_path: Path,
    corpus: list[dict],
    valid_titles: set[str],
    window_index,
    config: dict,
    out_dir: Path,
    modes: tuple[str, ...],
) -> dict:
    questions = load_jsonl(questions_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = Path("runs/step6") / split_name
    trace_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}

    for mode, flags in STEP6_MODES:
        if mode not in modes:
            continue
        out_path = out_dir / f"{mode}.jsonl"
        if out_path.exists() and not validate_run(questions, load_jsonl(out_path)):
            metrics[mode] = write_run(out_path, questions, load_jsonl(out_path))
            print(f"[{split_name}:{mode}] reused valid {out_path} (EM={metrics[mode]['overall']['exact_match']:.4f})", flush=True)
            continue

        checkpoint = trace_dir / f"{mode}.checkpoint.jsonl"
        done = {r["prediction"]["id"]: r for r in load_jsonl(checkpoint)} if checkpoint.exists() else {}
        for idx, row in enumerate(questions, 1):
            qid = row["id"]
            if qid in done:
                continue
            started = perf_counter()
            answers, titles, trace = answer_final_question(
                row["question"],
                config,
                window_index,
                valid_titles=valid_titles,
                **flags,
            )
            trace["wall_seconds"] = perf_counter() - started
            pred = {
                "id": qid,
                "question": row["question"],
                "type": row["type"],
                "answers": answers,
                "context_titles": titles,
            }
            record = {"prediction": pred, "trace": trace}
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            done[qid] = record
            print(f"[{split_name}:{mode}] {qid} ({idx}/{len(questions)}) {trace['wall_seconds']:.2f}s -> {answers[0]['answer_candidate'][:60]}", flush=True)

        predictions = [done[row["id"]]["prediction"] for row in questions]
        metrics[mode] = write_run(out_path, questions, predictions)
        print(f"[{split_name}:{mode}] complete: EM={metrics[mode]['overall']['exact_match']:.4f}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test", "both"), default="both")
    parser.add_argument("--modes", nargs="+", default=[m for m, _ in STEP6_MODES])
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--embedding-cache-dir", type=Path, default=Path(".cache/embeddings"))
    args = parser.parse_args()

    corpus = load_jsonl(args.corpus)
    valid_titles = {row["title"] for row in corpus}
    config = resolve_final_config(None)
    window_index = build_sentence_index(corpus, config, args.embedding_cache_dir)
    if config.get("final_engine") == "robust":
        from robust_pipeline import warm_robust_models
        warm_robust_models(config)

    all_metrics = {}
    if args.split in ("dev", "both"):
        all_metrics["dev"] = run_split(
            "dev",
            Path("data/questions_dev.jsonl"),
            corpus,
            valid_titles,
            window_index,
            config,
            Path("runs/dev"),
            tuple(args.modes),
        )
    if args.split in ("test", "both"):
        all_metrics["test"] = run_split(
            "test",
            Path("data/questions_test.jsonl"),
            corpus,
            valid_titles,
            window_index,
            config,
            Path("runs/test"),
            tuple(args.modes),
        )
    write_json(Path("runs/step6_metrics.json"), all_metrics)


if __name__ == "__main__":
    main()
