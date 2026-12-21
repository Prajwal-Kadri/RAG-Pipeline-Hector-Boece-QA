"""Assemble, clean, deduplicate, and format the final Hector Boece corpus CSV."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import re
from statistics import median
from typing import Any

from common import load_jsonl, save_jsonl

RAW_FILES = [
    Path("local/raw/wikipedia_docs.jsonl"),
    Path("local/raw/wikisource_docs.jsonl"),
    Path("local/raw/archive_docs.jsonl"),
]

# Explicit blocklist for false-positive search hits (different people/works sharing a surname)
TITLE_BLOCKLIST_SUBSTRINGS = (
    "Ker, John Bellenden",
    "Étienne de la Boéce",
    "Etienne de la Boéce",
    "Boéce",
    "Aloysius Bellecius",
    "Mountstuart Elphinstone",
    "William George Keith Elphinstone",
    "1842 retreat from Kabul",
    "El Rosario",
    "Vol 31 Kennett",
    "Vol 3:13",
    "Leslie, William (1657-1727)",
    "Havelock, Henry",
    "Archdiocese of Glasgow",
    "Biographical Dictionary of Modern Rationalists",
    "The Complete Works of Geoffrey Chaucer",
    "Catholic Encyclopedia (1913)/Bodone",
    "Catholic Encyclopedia (1913)/Petrus Boeri",
    "Bishop of London",
    "Hugh Chisholm",
    "John William Cousin",
    "Sibly, Ebenezer",
    "Legge, James",
    "Tudor Period",
    "Browne, James",
    "Farquhar, Walter",
    "Christie, Hugh",
    "Jenkes, Henry",
    "Thomson, David",
    "Scott, Robert Eden",
    "Dunbar, James",
    "Dickie, George",
    "Macdonald, Angus",
    "Gordon, Theodore",
    "Farquharson, James",
    "Gleig, George",
    "Mearns, Duncan",
    "Gregory (family)",
    "Ogilvie, William",
)

TITLE_BLOCKLIST_EXACT = {
    "Wikisource",
    "A Short Biographical Dictionary of English Literature",
    "Wikisource: 1911 Encyclopædia Britannica/Aberdeen (city)",
}

TRAILING_WIKI_HEADERS = {
    "references",
    "external links",
    "further reading",
    "see also",
    "sources",
    "bibliography",
    "citations",
    "notes",
}


def strip_wiki_trailing_bib(text: str) -> str:
    """Strip trailing Wikipedia bibliography/reference/external-link sections."""
    lines = text.splitlines()
    # Find earliest trailing boilerplate section heading near the tail (last 40% or any exact match
    # followed only by bibliographic/stub sections)
    cut_idx = len(lines)
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip().lower()
        if stripped in TRAILING_WIKI_HEADERS:
            # Check if everything after i (excluding other trailing headers) looks like refs/links/empty
            after = [ln.strip() for ln in lines[i + 1 :] if ln.strip()]
            if not after or all(
                ln.lower() in TRAILING_WIKI_HEADERS
                or any(tok in ln for tok in ("ISBN", "OCLC", "doi:", "http", "via Wikisource", "{{cite", "{{citation", "Retrieved", "pp.", "p. ", "(19", "(18", "(20"))
                or len(ln) < 220
                for ln in after
            ):
                cut_idx = i
            else:
                break
    out = "\n".join(lines[:cut_idx])
    # Also remove any stray MediaWiki CS1 template warnings if any remained mid-text
    out = re.sub(r"\{\{cit(?:e|ation)[^}]*\}\}:[^\n]*", "", out)
    return out


def normalize_text(text: str, source: str = "") -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove lingering zero-width / soft-hyphen characters
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # Normalize non-breaking spaces to normal spaces
    text = text.replace("\u00a0", " ")
    if source == "wikipedia":
        text = strip_wiki_trailing_bib(text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_clean_prose(title: str, text: str) -> tuple[bool, str]:
    if title in TITLE_BLOCKLIST_EXACT or any(bad in title for bad in TITLE_BLOCKLIST_SUBSTRINGS):
        return False, "blocklisted_title"
    if len(text) < 300:
        return False, "too_short"
    words = text.split()
    if len(words) < 45:
        return False, "too_few_words"
    # Reject pages that look like raw HTML leftovers
    if re.search(r"<(?:div|span|table|tr|td|script|style)\b", text, re.I):
        return False, "html_leftovers"
    # Reject noisy OCR where non-alphanumeric symbol ratio is abnormally high
    alpha_chars = sum(c.isalpha() for c in text)
    if alpha_chars / max(len(text), 1) < 0.60:
        return False, "low_alpha_ratio"
    return True, "ok"


def main() -> None:
    all_raw: list[dict[str, Any]] = []
    for path in RAW_FILES:
        if path.exists():
            rows = load_jsonl(path)
            print(f"Loaded {len(rows)} raw rows from {path}")
            all_raw.extend(rows)
        else:
            print(f"[WARN] Missing raw file: {path}")

    seen_pageids: set[int] = set()
    seen_titles: set[str] = set()
    seen_hashes: set[str] = set()

    kept_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    rejected: list[tuple[str, str]] = []

    for row in all_raw:
        title = re.sub(r"\s+", " ", str(row["title"])).strip()
        pageid = int(row["pageid"])
        text = normalize_text(str(row["text"]), source=str(row.get("source", "")))

        ok, reason = is_clean_prose(title, text)
        if not ok:
            rejected.append((title, reason))
            continue

        norm_title = title.casefold()
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        if pageid in seen_pageids:
            rejected.append((title, "duplicate_pageid"))
            continue
        if norm_title in seen_titles:
            rejected.append((title, "duplicate_title"))
            continue
        if text_hash in seen_hashes:
            rejected.append((title, "duplicate_text"))
            continue

        seen_pageids.add(pageid)
        seen_titles.add(norm_title)
        seen_hashes.add(text_hash)

        kept_rows.append({"title": title, "pageid": pageid, "text": text})
        manifest_rows.append(
            {
                "title": title,
                "pageid": pageid,
                "source": row.get("source", "unknown"),
                "url": row.get("url", ""),
                "char_count": len(text),
                "word_count": len(text.split()),
                "discovery_reason": row.get("discovery_reason", row.get("book_title", "curated")),
            }
        )

    # Sort deterministically by source priority (core Hector Boece first, then alphabetical)
    out_csv = Path("local/data/corpus.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["title", "pageid", "text"])
        writer.writeheader()
        for r in kept_rows:
            writer.writerow(r)

    out_manifest = Path("local/data/corpus_manifest.jsonl")
    save_jsonl(out_manifest, manifest_rows)

    # Summary statistics
    by_source: dict[str, int] = {}
    for m in manifest_rows:
        by_source[m["source"]] = by_source.get(m["source"], 0) + 1

    char_counts = [m["char_count"] for m in manifest_rows]
    word_counts = [m["word_count"] for m in manifest_rows]

    print("\n=== Corpus Build Summary ===")
    print(f"Total documents kept: {len(kept_rows)}")
    print(f"Rejected/deduped: {len(rejected)}")
    for title, reason in rejected[:25]:
        print(f"  - [{reason}] {title}")
    print(f"By source: {by_source}")
    if char_counts:
        print(
            f"Chars: min={min(char_counts)}, median={int(median(char_counts))}, "
            f"max={max(char_counts)}, total={sum(char_counts):,}"
        )
        print(
            f"Words: min={min(word_counts)}, median={int(median(word_counts))}, "
            f"max={max(word_counts)}, total={sum(word_counts):,}"
        )
    print(f"Wrote {out_csv} and {out_manifest}")


if __name__ == "__main__":
    main()
