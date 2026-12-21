"""Generate Step 4 and Step 5 test runs from finalized dev-calibrated configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from answer_assembly import generate_assembled_candidates, plan_requirements
from answer_rerank import abstention_features, filter_and_attribute_citations, numsources_rerank
from context_rerank import cross_encoder_rerank
from eval_generation import load_jsonl, validate_run
from evaluate_step4_dev import abstain_rows, write_json, write_run
from generate import generate_candidates
from pipeline import answer_single_question
from retrieve_rrf import build_retriever
from sentence_windows import build_sentence_index


def _load_or_build_base_contexts(questions: list[dict], rrf_rows: list[dict], config: dict) -> dict[str, list[dict]]:
    pools = {row["id"]: row["contexts"] for row in rrf_rows}
    model_name = config["cross_encoder"]["model_name"]
    top_k = config["generation"]["top_k_contexts"]
    return {
        row["id"]: cross_encoder_rerank(row["question"], pools[row["id"]], model_name)[:top_k]
        for row in questions
    }


def _run_parser_fixed_baseline(
    questions: list[dict],
    base_contexts: dict[str, list[dict]],
    config: dict,
    out_path: Path,
) -> list[dict]:
    if out_path.exists():
        rows = load_jsonl(out_path)
        if not validate_run(questions, rows):
            return rows

    checkpoint = out_path.with_suffix(".checkpoint.jsonl")
    done = {row["id"]: row for row in load_jsonl(checkpoint)} if checkpoint.exists() else {}
    generation = config["generation"]
    prompt_key = config["baseline_rag"]["prompt"]
    llm_kwargs = {k: generation[k] for k in ("model_name", "temperature", "seed") if k in generation}

    results = []
    for row in questions:
        qid = row["id"]
        if qid not in done:
            contexts = base_contexts[qid]
            answers = generate_candidates(
                row["question"], contexts, prompt_key, num_candidates=generation["num_candidates"], **llm_kwargs
            )
            answers = numsources_rerank(answers, row["question"], contexts)
            pred = {
                "id": qid,
                "question": row["question"],
                "type": row["type"],
                "answers": answers,
                "context_titles": [c["title"] for c in contexts],
            }
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(pred, ensure_ascii=False) + "\n")
            done[qid] = pred
            print(f"[step4 baseline] {qid} done", flush=True)
        results.append(done[qid])
    write_run(out_path, questions, results)
    return results


def _run_step4_test(
    questions: list[dict],
    corpus: list[dict],
    rrf_rows: list[dict],
    step4_config: dict,
    out_dir: Path,
    work_dir: Path,
) -> dict:
    metrics = {}
    base_contexts = _load_or_build_base_contexts(questions, rrf_rows, step4_config)
    baseline = _run_parser_fixed_baseline(
        questions, base_contexts, step4_config, work_dir / "baseline_rag.jsonl"
    )
    metrics["step4_baseline_rag"] = json.loads((work_dir / "baseline_rag.metrics.json").read_text(encoding="utf-8"))

    abstain_path = out_dir / "abstain.jsonl"
    if abstain_path.exists() and not validate_run(questions, load_jsonl(abstain_path)):
        abstained = load_jsonl(abstain_path)
    else:
        features_path = work_dir / "confidence_features.json"
        if features_path.exists():
            features = json.loads(features_path.read_text(encoding="utf-8"))
        else:
            features = {
                row["id"]: abstention_features(
                    row["answers"], row["question"], base_contexts[row["id"]], step4_config
                )
                for row in baseline
            }
            write_json(features_path, features)
        abstained = abstain_rows(baseline, features, step4_config)
        write_run(abstain_path, questions, abstained)
    metrics["abstain"] = json.loads(abstain_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    print("test/abstain.jsonl complete", flush=True)

    cite_path = out_dir / "cite.jsonl"
    if cite_path.exists() and not validate_run(questions, load_jsonl(cite_path)):
        cited = load_jsonl(cite_path)
    else:
        cited = [
            {
                **row,
                "answers": filter_and_attribute_citations(
                    row["answers"], row["question"], base_contexts[row["id"]], step4_config
                ),
            }
            for row in baseline
        ]
        write_run(cite_path, questions, cited)
    metrics["cite"] = json.loads(cite_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    print("test/cite.jsonl complete", flush=True)

    multihop_path = out_dir / "multihop.jsonl"
    if not (multihop_path.exists() and not validate_run(questions, load_jsonl(multihop_path))):
        checkpoint = work_dir / "multihop.checkpoint.jsonl"
        done = {row["id"]: row for row in load_jsonl(checkpoint)} if checkpoint.exists() else {}
        retriever = build_retriever(corpus, step4_config)
        rows = []
        for idx, row in enumerate(questions, 1):
            qid = row["id"]
            if qid not in done:
                answers, titles = answer_single_question(
                    row["question"], step4_config, retriever=retriever, use_multihop=True
                )
                pred = {
                    "id": qid,
                    "question": row["question"],
                    "type": row["type"],
                    "answers": answers,
                    "context_titles": titles,
                }
                with checkpoint.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(pred, ensure_ascii=False) + "\n")
                done[qid] = pred
                print(f"[multihop] {qid} ({idx}/{len(questions)})", flush=True)
            rows.append(done[qid])
        write_run(multihop_path, questions, rows)
    metrics["multihop"] = json.loads(multihop_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    print("test/multihop.jsonl complete", flush=True)
    return metrics


def _run_step5_test(
    questions: list[dict],
    base_contexts: dict[str, list[dict]],
    window_index,
    config: dict,
    out_dir: Path,
    work_dir: Path,
) -> dict:
    generation = config["generation"]
    llm_kwargs = {k: generation[k] for k in ("model_name", "temperature", "seed") if k in generation}
    plans_path = work_dir / "requirement_plans.jsonl"
    plans = {row["id"]: row["plan"] for row in load_jsonl(plans_path)} if plans_path.exists() else {}
    metrics = {}

    for mode in ("improve_1", "improve_2"):
        out_path = out_dir / f"{mode}.jsonl"
        if out_path.exists() and not validate_run(questions, load_jsonl(out_path)):
            metrics[mode] = json.loads(out_path.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            continue
        checkpoint = work_dir / f"{mode}.checkpoint.jsonl"
        records = {r["prediction"]["id"]: r for r in load_jsonl(checkpoint)} if checkpoint.exists() else {}
        for idx, row in enumerate(questions, 1):
            qid, question = row["id"], row["question"]
            if qid in records:
                continue
            started = perf_counter()
            if mode == "improve_1":
                contexts, _ = window_index.retrieve(question)
                model_contexts = [{k: c[k] for k in ("chunk_id", "title", "text", "score") if k in c} for c in contexts]
                answers = generate_candidates(
                    question, model_contexts, config["baseline_rag"]["prompt"],
                    num_candidates=generation["num_candidates"], **llm_kwargs,
                )
                answers = numsources_rerank(answers, question, model_contexts)
                trace = {"contexts": contexts}
            else:
                contexts = base_contexts[qid]
                settings = config["answer_assembly"]
                if qid not in plans:
                    plans[qid] = plan_requirements(question, llm_kwargs, settings["max_requirements"])
                    plans_path.parent.mkdir(parents=True, exist_ok=True)
                    with plans_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"id": qid, "question": question, "plan": plans[qid]}, ensure_ascii=False) + "\n")
                answers, trace = generate_assembled_candidates(
                    question, contexts, plans[qid], llm_kwargs,
                    settings["max_candidates"], settings["max_answer_words"],
                )
                trace["contexts"] = contexts
            trace["elapsed_seconds"] = perf_counter() - started
            pred = {
                "id": qid,
                "question": question,
                "type": row["type"],
                "answers": answers,
                "context_titles": [c["title"] for c in contexts],
            }
            record = {"prediction": pred, "trace": trace}
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            records[qid] = record
            print(f"[{mode}] {qid} ({idx}/{len(questions)})", flush=True)
        predictions = [records[row["id"]]["prediction"] for row in questions]
        metrics[mode] = write_run(out_path, questions, predictions)
        print(f"test/{mode}.jsonl complete", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/questions_test.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--rrf-run", type=Path, default=Path("runs/test/rrf.jsonl"))
    parser.add_argument("--step4-config", type=Path, default=Path("runs/step4/config.json"))
    parser.add_argument("--final-config", type=Path, default=Path("runs/relation_repair/config.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/test"))
    parser.add_argument("--embedding-cache-dir", type=Path, default=Path(".cache/embeddings"))
    args = parser.parse_args()

    questions = load_jsonl(args.questions)
    corpus = load_jsonl(args.corpus)
    rrf_rows = load_jsonl(args.rrf_run)
    step4_config = json.loads(args.step4_config.read_text(encoding="utf-8"))
    final_config = json.loads(args.final_config.read_text(encoding="utf-8"))

    metrics = _run_step4_test(
        questions, corpus, rrf_rows, step4_config, args.out_dir, Path("runs/step4/test")
    )
    base_contexts = _load_or_build_base_contexts(questions, rrf_rows, final_config)
    window_index = build_sentence_index(corpus, final_config, args.embedding_cache_dir)
    metrics.update(
        _run_step5_test(
            questions, base_contexts, window_index, final_config, args.out_dir, Path("runs/improvements/test")
        )
    )
    write_json(Path("runs/test_step4_step5_metrics.json"), metrics)
    print(json.dumps({k: v["overall"] for k, v in metrics.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
