"""Inspect all harvested raw titles, lengths, and potential noise before building corpus.csv."""

from __future__ import annotations

from pathlib import Path
from common import load_jsonl


def main() -> None:
    for name in ("wikipedia_docs.jsonl", "wikisource_docs.jsonl", "archive_docs.jsonl"):
        p = Path("local/raw") / name
        if not p.exists():
            print(f"=== {name}: MISSING ===")
            continue
        rows = load_jsonl(p)
        print(f"\n=== {name}: {len(rows)} docs ===")
        for i, r in enumerate(rows, 1):
            reason = r.get("discovery_reason", r.get("book_title", ""))
            print(f"{i:3d}. {r['title']} | pid={r['pageid']} | {len(r['text'])} chars | {reason}")


if __name__ == "__main__":
    main()
