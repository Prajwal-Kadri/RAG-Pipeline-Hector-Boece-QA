"""Inspect chapter boundaries and OCR quality in selected Internet Archive books."""

from __future__ import annotations

import re
from pathlib import Path
from common import polite_get


def download_if_needed(ident: str) -> Path:
    cache_dir = Path("local/raw/ia_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{ident}_djvu.txt"
    if not p.exists():
        url = f"https://archive.org/download/{ident}/{ident}_djvu.txt"
        print(f"Downloading {url}...", flush=True)
        resp = polite_get(url, timeout=(5, 45))
        p.write_text(resp.text, encoding="utf-8")
    return p


def main() -> None:
    # 1. Studies in the History and Development of the University of Aberdeen (1906)
    p1 = download_if_needed("studiesinhistory00andeuoft")
    t1 = p1.read_text(encoding="utf-8")
    for kw in [
        "BISHOP WILLIAM ELPHINSTONE.",
        "HECTOR BOECE AND THE PRINCIPALS.",
        "THE MAKER OF MARISCHAL COLLEGE",
        "THE UNIVERSITY'S CONTRIBUTION TO PHILOSOPHY.",
        "THE HISTORIANS.",
        "NATURAL SCIENCE IN THE ABERDEEN UNIVERSITIES.",
        "NEW TESTAMENT LEARNING IN THE UNIVERSITIES.",
        "THE FACULTY OF LAW.",
        "FOUR CENTURIES OF MEDICINE IN ABERDEEN.",
        "THE ABERDEEN UNIVERSITY EDUCATOR.",
        "THE BUILDINGS.",
        "COLLECTIONS TOWARDS A BIBLIOGRAPHY",
    ]:
        positions = [m.start() for m in re.finditer(re.escape(kw), t1)]
        print(f"studiesinhistory: {kw!r} -> {positions}")

    # 2. The Buik of the Croniclis of Scotland (1858, Turnbull Preface)
    p2 = download_if_needed("buikofcronicliso01boec")
    t2 = p2.read_text(encoding="utf-8")
    for kw in ["PREFACE.", "INTRODUCTION.", "THE BUIK OF THE CRONICLIS", "LIB. I."]:
        positions = [m.start() for m in re.finditer(re.escape(kw), t2)]
        print(f"buikofcronicliso01boec: {kw!r} -> {positions[:5]}")

    # 3. Hectoris Boetii Murthlacensium et Aberdonensium Episcoporum Vitae (1894, ed. James Moir)
    p3 = download_if_needed("hectorisboetiim00boecgoog")
    t3 = p3.read_text(encoding="utf-8")
    print("hectorisboetiim00boecgoog len:", len(t3))
    print("Sample around char 15000:\n", t3[15000:17000])


if __name__ == "__main__":
    main()
