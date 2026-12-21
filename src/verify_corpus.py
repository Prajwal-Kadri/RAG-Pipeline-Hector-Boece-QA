"""Verify schema, cleanliness, uniqueness, and topical coverage of local/data/corpus.csv."""

from __future__ import annotations

import csv
from pathlib import Path
import re
import sys

# Allow very large text fields in CSV (e.g. > 128 KB chapters)
csv.field_size_limit(10 * 1024 * 1024)


def main() -> int:
    csv_path = Path("local/data/corpus.csv")
    if not csv_path.exists():
        print(f"FAIL: {csv_path} does not exist.")
        return 1

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["title", "pageid", "text"], (
            f"Unexpected columns: {reader.fieldnames}"
        )
        rows = list(reader)

    print(f"Loaded {len(rows)} rows with exact columns {reader.fieldnames}")
    if len(rows) < 100:
        print(f"FAIL: Expected >= 100 documents, got {len(rows)}")
        return 1

    titles: set[str] = set()
    pageids: set[int] = set()
    boece_mentions = 0
    elphinstone_mentions = 0
    aberdeen_mentions = 0
    scotorum_mentions = 0

    for idx, row in enumerate(rows):
        title = row["title"]
        text = row["text"]
        try:
            pid = int(row["pageid"])
        except ValueError:
            print(f"FAIL: Row {idx} pageid is not an integer: {row['pageid']!r}")
            return 1

        if not title or not text:
            print(f"FAIL: Row {idx} has empty title or text")
            return 1
        if title.casefold() in titles:
            print(f"FAIL: Duplicate title: {title!r}")
            return 1
        if pid in pageids:
            print(f"FAIL: Duplicate pageid: {pid}")
            return 1
        if re.search(r"<(?:div|span|table|script|style|p)\b", text, re.I):
            print(f"FAIL: HTML tag detected in {title!r}")
            return 1
        if "{{" in text or "}}" in text:
            print(f"WARN: Possible template braces in {title!r}")

        titles.add(title.casefold())
        pageids.add(pid)

        low = text.lower()
        if "boece" in low or "boethius" in low:
            boece_mentions += 1
        if "elphinstone" in low:
            elphinstone_mentions += 1
        if "aberdeen" in low:
            aberdeen_mentions += 1
        if "scotorum" in low or "history of scotland" in low or "chronicles of scotland" in low:
            scotorum_mentions += 1

    # Simulate HW4 HF Usage Instructions:
    # by_title = {row["title"]: row for row in corpus}
    by_title = {r["title"]: {"title": r["title"], "pageid": int(r["pageid"]), "text": r["text"]} for r in rows}
    assert len(by_title) == len(rows)

    print(f"PASS: All {len(rows)} rows valid, unique titles & int64 pageids, clean text.")
    print(f"Coverage checks:")
    print(f"  Docs mentioning Boece/Boethius: {boece_mentions}")
    print(f"  Docs mentioning Elphinstone:    {elphinstone_mentions}")
    print(f"  Docs mentioning Aberdeen:       {aberdeen_mentions}")
    print(f"  Docs mentioning Historia/Chron: {scotorum_mentions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
