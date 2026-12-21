"""Answer one supplied question; does not load any dev/test question files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_generation import load_jsonl
from general_agent import answer_question
from sentence_windows import build_sentence_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question', required=True)
    parser.add_argument('--config', type=Path, default=Path('config.general_agent.json'))
    parser.add_argument('--corpus', type=Path, default=Path('data/corpus.jsonl'))
    parser.add_argument('--embedding-cache-dir', type=Path)
    parser.add_argument('--trace', type=Path, help='Optional NEW file for trace and API usage; never overwrites')
    args = parser.parse_args()
    if args.trace and args.trace.exists():
        raise FileExistsError('Choose a new trace path; existing files are preserved')
    config = json.loads(args.config.read_text())
    index = build_sentence_index(load_jsonl(args.corpus), config, args.embedding_cache_dir)
    usage = []
    def save(record):
        if not args.trace:
            return
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        with args.trace.open('x') as handle:
            json.dump({'question': args.question, **record, 'api_usage': usage}, handle,
                      ensure_ascii=False, indent=2)
            handle.write('\n')
    try:
        answer, trace = answer_question(args.question, index, config, on_record=usage.append)
    except Exception as exc:
        save({'error_type': type(exc).__name__})
        raise
    save({'answer': answer, 'trace': trace})
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == '__main__':
    main()
