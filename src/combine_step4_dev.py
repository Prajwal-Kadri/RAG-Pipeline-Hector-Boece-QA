"""Preview all three Step 4 capabilities on dev using cached multihop answers.

This is not the assignment's final system: additional improvements and final
selection remain separate. No new generation calls or test data are used.
"""

import argparse
import hashlib
import json
from pathlib import Path

from answer_rerank import apply_abstention, filter_and_attribute_citations
from eval_generation import load_jsonl
from evaluate_step4_dev import write_json, write_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/step4"))
    args = parser.parse_args()
    config_path = args.runs_dir / "config.json"
    config = json.loads(config_path.read_text())
    if config["cite"].get("numbered_prompt", True):
        raise ValueError("Cached multihop answers use the baseline prompt; numbered citations need fresh generation")
    directory = args.runs_dir / "dev"
    input_path = directory / "multihop.jsonl"
    trace_path = directory / "multihop_trace.jsonl"
    rows = load_jsonl(input_path)
    traces = {row["id"]: row for row in load_jsonl(trace_path)}
    combined = []
    for row in rows:
        contexts = traces[row["id"]]["answer_contexts"]
        answers = filter_and_attribute_citations(row["answers"], row["question"], contexts, config)
        answers = apply_abstention(answers, row["question"], contexts, config)
        combined.append({**row, "answers": answers})
        print(f"Combined capabilities: {row['id']}", flush=True)
    metrics = write_run(directory / "combined_preview.jsonl", load_jsonl(Path("data/questions_dev.jsonl")), combined)
    write_json(directory / "combined_preview.inputs.json", {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (config_path, input_path, trace_path, Path("src/answer_rerank.py"), Path("src/context_rerank.py"), Path(__file__))
    })
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
