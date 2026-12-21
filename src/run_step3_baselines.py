"""Step 3 runner: execute closed_book and HW3 baseline_rag on dev and test, then score.

Reuses HW3's retrieve_rrf.py, pipeline.py (cross + p1 + numsources), and eval_generation.py
without altering the HW3 pipeline logic or evaluation metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from closed_book import run_closed_book
from eval_generation import evaluate, format_report, gold_answer_list, load_jsonl, normalize_answer, validate_run

csv.field_size_limit(10 * 1024 * 1024)


def prepare_corpus_jsonl(config: dict, out_jsonl: Path, local_csv: Path | None = None) -> Path:
    """Materialize corpus as JSONL for src/retrieve_rrf.py from HF or local CSV."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if local_csv is not None and local_csv.exists():
        with local_csv.open("r", encoding="utf-8", newline="") as src, out_jsonl.open("w", encoding="utf-8") as dst:
            for row in csv.DictReader(src):
                dst.write(
                    json.dumps(
                        {"title": row["title"], "pageid": int(row["pageid"]), "text": row["text"]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return out_jsonl

    from datasets import load_dataset

    dataset_id = config["corpus_dataset"]
    corpus = load_dataset(dataset_id, split="train")
    corpus.to_json(str(out_jsonl), force_ascii=False)
    return out_jsonl


def compute_false_abstention_rate(gold_rows: list[dict], run_rows: list[dict]) -> float:
    """Share of answerable questions where answers[0] is 'unanswerable'."""
    by_id = {row["id"]: row for row in run_rows if isinstance(row.get("id"), str)}
    answerable = 0
    false_abstentions = 0
    for gold in gold_rows:
        gold_answers = gold_answer_list((gold.get("answers") or {}).get("text"))
        if not gold_answers:
            continue
        answerable += 1
        top = (by_id.get(gold["id"], {}).get("answers") or [{}])[0]
        pred = normalize_answer(top.get("answer_candidate", ""))
        if pred == "unanswerable":
            false_abstentions += 1
    return (false_abstentions / answerable) if answerable else 0.0


def score_and_print(label: str, gold_path: Path, run_path: Path) -> None:
    gold_rows = load_jsonl(gold_path)
    run_rows = load_jsonl(run_path)
    errors = validate_run(gold_rows, run_rows)
    print(f"\n=== {label} ({run_path}) ===")
    if errors:
        print("VALIDATION ERRORS:", "; ".join(errors[:5]))
    metrics = evaluate(gold_rows, run_rows)
    print(format_report(metrics))
    far = compute_false_abstention_rate(gold_rows, run_rows)
    print(f"false_abstention_rate={far:.4f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Step 3 closed_book and baseline_rag on dev and test.")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--dev-questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--test-questions", type=Path, default=Path("data/questions_test.jsonl"))
    parser.add_argument("--local-corpus-csv", type=Path, default=None)
    parser.add_argument("--corpus-jsonl", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args(argv)

    for qpath in (args.dev_questions, args.test_questions):
        if not qpath.exists():
            print(f"Missing question split: {qpath}")
            return 1

    config = json.loads(args.config.read_text(encoding="utf-8"))
    base_cfg = config.get("baseline_rag", {})
    context_reranker = base_cfg.get("context_reranker", "cross")
    prompt_id = base_cfg.get("prompt", "p1")
    answer_reranker = base_cfg.get("answer_reranker", "numsources")

    from pipeline import run_generation
    from retrieve_rrf import run as run_rrf

    prepare_corpus_jsonl(config, args.corpus_jsonl, local_csv=args.local_corpus_csv)

    for split_name, qpath in (("dev", args.dev_questions), ("test", args.test_questions)):
        split_dir = args.runs_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        cb_out = split_dir / "closed_book.jsonl"
        run_closed_book(qpath, args.config, cb_out)
        score_and_print(f"{split_name}/closed_book", qpath, cb_out)

        rrf_out = split_dir / "rrf.jsonl"
        run_rrf(qpath, args.corpus_jsonl, args.config, rrf_out)

        rag_out = split_dir / "baseline_rag.jsonl"
        run_generation(
            questions_path=qpath,
            rrf_run_path=rrf_out,
            config_path=args.config,
            context_reranker=context_reranker,
            prompt_id=prompt_id,
            answer_reranker=answer_reranker,
            out_path=rag_out,
            regenerate=args.regenerate,
        )
        score_and_print(f"{split_name}/baseline_rag", qpath, rag_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
