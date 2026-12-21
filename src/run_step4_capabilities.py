import argparse
import json
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_step4_pipeline
from retrieve_rrf import build_retriever, load_jsonl, run as run_rrf
from run_step3_baselines import prepare_corpus_jsonl, score_and_print


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--dev-questions", type=Path, default=Path("data/questions_dev.jsonl"))
    parser.add_argument("--test-questions", type=Path, default=Path("data/questions_test.jsonl"))
    parser.add_argument("--local-corpus-csv", type=Path, default=None)
    parser.add_argument("--corpus-jsonl", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    prepare_corpus_jsonl(config, args.corpus_jsonl, local_csv=args.local_corpus_csv)
    articles = load_jsonl(args.corpus_jsonl)
    retriever = build_retriever(articles, config)

    for split_name, qpath in (("dev", args.dev_questions), ("test", args.test_questions)):
        split_dir = args.runs_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        rrf_out = split_dir / "rrf.jsonl"
        if not rrf_out.exists():
            run_rrf(qpath, args.corpus_jsonl, args.config, rrf_out)

        multihop_out = split_dir / "multihop.jsonl"
        run_step4_pipeline(
            questions_path=qpath,
            config_path=args.config,
            out_path=multihop_out,
            retriever=retriever,
            use_multihop=True,
        )
        score_and_print(f"{split_name}/multihop", qpath, multihop_out)

        abstain_out = split_dir / "abstain.jsonl"
        run_step4_pipeline(
            questions_path=qpath,
            config_path=args.config,
            out_path=abstain_out,
            rrf_run_path=rrf_out,
            use_abstain=True,
        )
        score_and_print(f"{split_name}/abstain", qpath, abstain_out)

        cite_out = split_dir / "cite.jsonl"
        run_step4_pipeline(
            questions_path=qpath,
            config_path=args.config,
            out_path=cite_out,
            rrf_run_path=rrf_out,
            use_cite=True,
        )
        score_and_print(f"{split_name}/cite", qpath, cite_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
