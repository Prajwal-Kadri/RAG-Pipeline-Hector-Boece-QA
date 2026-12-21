"""Convert the reviewed question CSV into fixed, stratified HW4 dev/test splits."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

TYPES = ("factoid", "complex", "multi_hop", "unanswerable")
csv.field_size_limit(10 * 1024 * 1024)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def convert_questions(source: Path, corpus_path: Path) -> list[dict]:
    corpus = {row["title"]: row["text"] for row in read_csv(corpus_path)}
    questions = []
    seen_ids = set()
    for row in read_csv(source):
        query_id = row["id"]
        if not query_id or query_id in seen_ids:
            raise ValueError(f"Missing or duplicate question ID: {query_id!r}")
        seen_ids.add(query_id)
        if row["type"] not in TYPES or not row["question"].strip():
            raise ValueError(f"Invalid question or type for ID {query_id}")
        titles = row["titles"].split(" | ")
        contexts = row["context"].split(" ||| ")
        if len(titles) != len(contexts):
            raise ValueError(f"Title/context count mismatch for ID {query_id}")
        for title, context in zip(titles, contexts):
            if not context or title not in corpus or context not in corpus[title]:
                raise ValueError(f"Non-verbatim context for ID {query_id}: {title}")
        answers = {
            "answer_start": row["answer_start"].split(" ||| "),
            "text": row["answer"].split(" ||| "),
            "context_index": row["context_index"].split(" ||| "),
        }
        if len({len(values) for values in answers.values()}) != 1:
            raise ValueError(f"Answer array length mismatch for ID {query_id}")
        if row["type"] == "unanswerable":
            if answers != {"answer_start": ["-1"], "text": [""], "context_index": ["-1"]}:
                raise ValueError(f"Invalid unanswerable metadata for ID {query_id}")
        else:
            for text, start, index in zip(
                answers["text"], answers["answer_start"], answers["context_index"]
            ):
                offset, context_index = int(start), int(index)
                if (
                    not text
                    or offset < 0
                    or not 0 <= context_index < len(contexts)
                    or contexts[context_index][offset : offset + len(text)] != text
                ):
                    raise ValueError(f"Invalid gold answer span for ID {query_id}")
        questions.append({
            "answers": answers,
            "context": contexts,
            "id": query_id,
            "question": row["question"],
            "title": titles,
            "type": row["type"],
        })
    counts = Counter(row["type"] for row in questions)
    if any(counts[qtype] < 10 or counts[qtype] % 2 for qtype in TYPES):
        raise ValueError(f"Each type must have an even count of at least 10: {dict(counts)}")
    return questions


def write_fixed_file(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise FileExistsError(f"Refusing to replace an existing different split: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/Pk_corpus.csv"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    questions = convert_questions(args.input, args.corpus)
    rng = random.Random(args.seed)
    dev_ids = set()
    for qtype in TYPES:
        ids = [row["id"] for row in questions if row["type"] == qtype]
        rng.shuffle(ids)
        dev_ids.update(ids[: len(ids) // 2])
    # Preserve source IDs, wording, evidence, offsets and relative row order.
    splits = {
        "dev": [row for row in questions if row["id"] in dev_ids],
        "test": [row for row in questions if row["id"] not in dev_ids],
    }
    manifest = {
        "source": args.input.as_posix(),
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "seed": args.seed,
        "method": "50/50 stratified by type; original order retained within each split",
        "splits": {},
    }
    for split, rows in splits.items():
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path = args.output_dir / f"questions_{split}.jsonl"
        write_fixed_file(path, content)
        counts = dict(Counter(row["type"] for row in rows))
        manifest["splits"][split] = {
            "file": path.as_posix(),
            "ids": [row["id"] for row in rows],
            "counts": counts,
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        }
        print(f"{path}: {len(rows)} questions; {counts}")
    write_fixed_file(
        args.output_dir / "questions_split_manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )


if __name__ == "__main__":
    main()
