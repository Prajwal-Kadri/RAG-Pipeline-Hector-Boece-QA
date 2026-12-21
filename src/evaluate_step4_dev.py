"""Evaluate each Step 4 capability on dev without replacing recorded baselines.

Abstention and citation verification reuse the same baseline candidates so the
comparison isolates post-processing. Only multihop makes new generation calls.
Gold fields are used solely for dev calibration and evaluation.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from answer_rerank import abstention_features, should_abstain, filter_and_attribute_citations
from context_rerank import cross_encoder_rerank
from eval_generation import evaluate, load_jsonl, validate_run
from llm_client import get_gateway_client
from pipeline import answer_single_question
from retrieve_rrf import build_retriever
from run_step3_baselines import compute_false_abstention_rate


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_run(path: Path, gold: list[dict], rows: list[dict]) -> dict:
    errors = validate_run(gold, rows)
    if errors:
        raise ValueError("; ".join(errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(path)
    metrics = evaluate(gold, rows)
    metrics["false_abstention_rate"] = compute_false_abstention_rate(gold, rows)
    write_json(path.with_suffix(".metrics.json"), metrics)
    return metrics


def abstain_rows(rows: list[dict], features: dict, config: dict) -> list[dict]:
    result = []
    for row in rows:
        answers = row["answers"]
        if should_abstain(features[row["id"]], config):
            answers = [{"answer_candidate": "unanswerable", "sources": []}] + answers[:-1]
        result.append({**row, "answers": answers})
    return result


def calibrate_abstention(gold: list[dict], rows: list[dict], features: dict, config: dict) -> tuple[dict, list[dict]]:
    """Pick an NLI threshold on dev; reject policies abstaining on >1/3 of answerable questions."""
    trials = []
    best = None
    values = sorted({f["max_entailment"] for f in features.values() if not f["already_abstained"]})
    boundaries = [(left + right) / 2 for left, right in zip(values, values[1:])]
    thresholds = sorted({0.0, 1.0, *values, *boundaries})
    for threshold in thresholds:
        trial = deepcopy(config)
        # Candidates come from one call and may be padded. They are not
        # independent samples, so this experiment uses the NLI signal alone.
        trial["abstain"].update(nli_threshold=threshold, min_agreement=0.0,
                                max_unanswerable_votes=trial["generation"]["num_candidates"] + 1)
        predictions = abstain_rows(rows, features, trial)
        metrics = evaluate(gold, predictions)
        far = compute_false_abstention_rate(gold, predictions)
        record = {"nli_threshold": threshold, "exact_match": metrics["overall"]["exact_match"],
                  "unanswerable_em": metrics["by_type"]["unanswerable"]["exact_match"],
                  "false_abstention_rate": far, "eligible": far <= 1 / 3 + 1e-9}
        trials.append(record)
        key = (record["exact_match"], -far, -threshold)
        if record["eligible"] and (best is None or key > best[0]):
            best = (key, trial)
    if best is None:
        raise ValueError("No dev abstention threshold satisfies the false-abstention constraint")
    return best[1], trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/parser_fix/dev/baseline_rag.jsonl"))
    parser.add_argument("--rrf-run", type=Path, default=Path("runs/dev/rrf.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/step4"))
    parser.add_argument("--reuse-from", type=Path, help="Reuse measured inference artifacts when only calibration or reporting changed")
    args = parser.parse_args()
    if args.questions.name != "questions_dev.jsonl":
        raise ValueError("This calibration runner accepts only questions_dev.jsonl; never calibrate on test")
    config = json.loads(args.config.read_text())
    config["cite"]["numbered_prompt"] = False  # isolate verification; reuse baseline prompt/candidates
    gold = load_jsonl(args.questions)
    baseline = load_jsonl(args.baseline)
    errors = validate_run(gold, baseline)
    if errors:
        raise ValueError("Invalid baseline: " + "; ".join(errors))
    if [row["id"] for row in gold] != [row["id"] for row in baseline]:
        raise ValueError("Baseline ID order differs from fixed dev split")
    if any(a["question"] != b["question"] for a, b in zip(gold, baseline)):
        raise ValueError("Baseline questions differ from fixed dev split")
    fingerprint_files = [args.config, args.questions, args.baseline, args.rrf_run, args.corpus]
    fingerprint_files.extend(Path("src") / name for name in (
        "generate.py", "pipeline.py", "retrieve_rrf.py", "answer_rerank.py", "context_rerank.py", "evaluate_step4_dev.py"))
    inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in fingerprint_files}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = args.out_dir / "inputs.json"
    if provenance.exists() and json.loads(provenance.read_text()) != inputs:
        raise ValueError("Step 4 inputs or implementation changed; use a fresh --out-dir")
    write_json(provenance, inputs)
    directory = args.out_dir / "dev"
    directory.mkdir(exist_ok=True)
    if args.reuse_from:
        previous_inputs = json.loads((args.reuse_from / "inputs.json").read_text())
        inference_inputs = {path: digest for path, digest in inputs.items() if Path(path).name != "evaluate_step4_dev.py"}
        if any(previous_inputs.get(path) != digest for path, digest in inference_inputs.items()):
            raise ValueError("Cannot reuse experiments with changed inference code, data, baseline or config")
        reused = {}
        for name in ("dev/confidence_features.json", "dev/cite.jsonl", "dev/multihop.jsonl", "dev/multihop_trace.jsonl", "api_usage.jsonl"):
            source, target = args.reuse_from / name, args.out_dir / name
            if not source.exists():
                continue
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise FileExistsError(target)
            shutil.copy2(source, target)
            reused[name] = {"source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        write_json(args.out_dir / "reused_artifacts.json", reused)
    results = {"baseline_rag": write_run(directory / "baseline_rag.jsonl", gold, baseline)}
    pools = {row["id"]: row["contexts"] for row in load_jsonl(args.rrf_run)}
    contexts = {}
    for row in baseline:
        ranked = cross_encoder_rerank(row["question"], pools[row["id"]], config["cross_encoder"]["model_name"])
        contexts[row["id"]] = ranked[:config["generation"]["top_k_contexts"]]
        if [c["title"] for c in contexts[row["id"]]] != row["context_titles"]:
            raise ValueError("Reconstructed contexts differ from baseline")
    features_path = directory / "confidence_features.json"
    if features_path.exists():
        features = json.loads(features_path.read_text())
    else:
        features = {}
        for row in baseline:
            features[row["id"]] = abstention_features(row["answers"], row["question"], contexts[row["id"]], config)
            print(f"Confidence measured: {row['id']}", flush=True)
        write_json(features_path, features)
    config, calibration = calibrate_abstention(gold, baseline, features, config)
    write_json(args.out_dir / "config.json", config)
    write_json(args.out_dir / "dev_calibration.json", calibration)
    results["abstain"] = write_run(directory / "abstain.jsonl", gold, abstain_rows(baseline, features, config))
    print("Abstention evaluation complete", flush=True)
    citation_path = directory / "cite.jsonl"
    if citation_path.exists():
        cited = load_jsonl(citation_path)
    else:
        cited = []
        for row in baseline:
            answers = filter_and_attribute_citations(row["answers"], row["question"], contexts[row["id"]], config)
            cited.append({**row, "answers": answers})
            print(f"Citations verified: {row['id']}", flush=True)
    results["cite"] = write_run(citation_path, gold, cited)
    print("Citation evaluation complete", flush=True)
    multihop_path = directory / "multihop.jsonl"
    if multihop_path.exists():
        multihop = load_jsonl(multihop_path)
    else:
        retriever = build_retriever(load_jsonl(args.corpus), config)
        checkpoint = directory / "multihop.checkpoint.jsonl"
        traces_path = directory / "multihop_trace.jsonl"
        multihop = load_jsonl(checkpoint) if checkpoint.exists() else []
        if [row["id"] for row in multihop] != [row["id"] for row in baseline[:len(multihop)]]:
            raise ValueError("Invalid multihop checkpoint order")
        client = get_gateway_client()
        original_create = client.chat.completions.create
        current_id = None
        def logged_create(*positional, **kwargs):
            response = original_create(*positional, **kwargs)
            record = {"time": datetime.now(timezone.utc).isoformat(), "id": current_id,
                      "model": response.model, "usage": response.usage.model_dump() if response.usage else None,
                      "content": response.choices[0].message.content}
            with (args.out_dir / "api_usage.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            return response
        client.chat.completions.create = logged_create
        try:
            for row in baseline[len(multihop):]:
                current_id = row["id"]
                trace = {}
                answers, titles = answer_single_question(row["question"], config, retriever=retriever,
                                                        use_multihop=True, trace=trace)
                prediction = {**row, "answers": answers, "context_titles": titles}
                with traces_path.open("a") as handle:
                    handle.write(json.dumps({"id": current_id, **trace}, ensure_ascii=False) + "\n")
                with checkpoint.open("a") as handle:
                    handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                multihop.append(prediction)
                print(f"Multi-hop answered: {current_id} ({len(multihop)}/{len(baseline)})", flush=True)
        finally:
            client.chat.completions.create = original_create
    results["multihop"] = write_run(multihop_path, gold, multihop)
    write_json(args.out_dir / "dev_metrics.json", results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
