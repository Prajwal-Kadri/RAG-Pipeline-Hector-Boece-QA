"""Validate and print official eval_generation tables across dev and test runs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eval_generation import evaluate, load_jsonl, validate_run
from run_step3_baselines import compute_false_abstention_rate

REQUIRED_RUNS = (
    "closed_book",
    "baseline_rag",
    "multihop",
    "abstain",
    "cite",
    "improve_1",
    "improve_2",
    "final",
    "final_no_multihop",
    "final_no_abstain",
    "final_no_cite",
)


def summarize_split(split: str, questions_path: Path, runs_dir: Path) -> list[dict]:
    gold = load_jsonl(questions_path)
    rows = []
    for name in REQUIRED_RUNS:
        run_path = runs_dir / f"{name}.jsonl"
        if not run_path.exists():
            rows.append({"split": split, "method": name, "missing": True})
            continue
        preds = load_jsonl(run_path)
        errors = validate_run(gold, preds)
        if errors:
            raise ValueError(f"{run_path} failed validation: {'; '.join(errors[:5])}")
        metrics = evaluate(gold, preds)
        far = compute_false_abstention_rate(gold, preds)
        rows.append(
            {
                "split": split,
                "method": name,
                "overall_em": metrics["overall"]["exact_match"],
                "factoid_em": metrics["by_type"]["factoid"]["exact_match"],
                "complex_em": metrics["by_type"]["complex"]["exact_match"],
                "multi_hop_em": metrics["by_type"]["multi_hop"]["exact_match"],
                "unanswerable_em": metrics["by_type"]["unanswerable"]["exact_match"],
                "source_precision": metrics["overall"]["mean_precision"],
                "source_recall": metrics["overall"]["mean_recall"],
                "false_abstention_rate": far,
            }
        )
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    all_rows = (
        summarize_split("test", root / "data" / "questions_test.jsonl", root / "runs" / "test")
        + summarize_split("dev", root / "data" / "questions_dev.jsonl", root / "runs" / "dev")
    )
    out_path = root / "runs" / "all_metrics_summary.json"
    out_path.write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    for split in ("dev", "test"):
        print(f"\n=== {split.upper()} ===")
        header = f"{'Method':18s} | {'EM':>6s} | {'Fact':>6s} | {'Comp':>6s} | {'MHop':>6s} | {'Unan':>6s} | {'Prec':>6s} | {'Rec':>6s} | {'FAR':>6s}"
        print(header)
        print("-" * len(header))
        for r in [x for x in all_rows if x["split"] == split]:
            if r.get("missing"):
                print(f"{r['method']:18s} | MISSING")
            else:
                print(
                    f"{r['method']:18s} | {r['overall_em']:6.4f} | {r['factoid_em']:6.4f} | "
                    f"{r['complex_em']:6.4f} | {r['multi_hop_em']:6.4f} | {r['unanswerable_em']:6.4f} | "
                    f"{r['source_precision']:6.4f} | {r['source_recall']:6.4f} | {r['false_abstention_rate']:6.4f}"
                )


if __name__ == "__main__":
    main()
