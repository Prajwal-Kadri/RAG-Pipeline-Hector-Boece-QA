"""Inspect specific passages in corpus.csv for lesser-known Hector Boece facts."""

from __future__ import annotations

import csv
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)


def main() -> None:
    rows = {r["title"]: r["text"] for r in csv.DictReader(Path("local/data/corpus.csv").open("r", encoding="utf-8"))}

    targets = [
        "Wikisource: Dictionary of National Biography, 1885-1900/Boece, Hector",
        "Wikisource: A biographical dictionary of eminent Scotsmen/Boece, Hector",
        "Wikisource: 1911 Encyclopædia Britannica/Boece, Hector",
        "Boece's Lives of the Bishops of Mortlach and Aberdeen (ed. Moir, 1894): Historical Introduction",
        "Aberdeen Quatercentenary Studies (1906): Hector Boece and the Principals",
        "Aberdeen Quatercentenary Studies (1906): Bishop William Elphinstone",
        "The Buik of the Croniclis of Scotland (1858): Editor's Preface on Hector Boece and Translators",
        "History of the University of Aberdeen (Bulloch, 1895): VII. The First Teachers and Curriculum (Hector Boece)",
        "History of the University of Aberdeen (Bulloch, 1895): V. The Erection of King's College",
        "Wikisource: Dictionary of National Biography, 1885-1900/Vaus, John",
        "Wikisource: Dictionary of National Biography, 1885-1900/Bellenden, John (fl.1533-1587)",
        "Wikisource: Dictionary of National Biography, 1885-1900/Stewart, William (1481?-1550?)",
        "Wikisource: Dictionary of National Biography, 1885-1900/Galloway, Alexander",
        "Canon Alexander Galloway",
        "Jodocus Badius",
        "Giovanni Ferrerio",
        "Thomas Davidson (printer)",
        "Panbride",
        "Tyrie, Aberdeenshire",
        "Fyvie",
        "Jan Standonck",
        "Collège de Montaigu",
        "Aberdeen Breviary",
        "Learmonth (noble family)",
        "Battle of Dupplin Moor",
    ]

    out = []
    for t in targets:
        if t not in rows:
            out.append(f"MISSING: {t}")
            continue
        txt = rows[t]
        out.append(f"\n==================== {t} ({len(txt)} chars) ====================")
        # Print first 6000 chars or chunks mentioning boece/aberd/elphin
        paras = [p.strip() for p in txt.split("\n\n") if p.strip()]
        shown = 0
        for idx, p in enumerate(paras):
            if idx < 6 or any(k in p.lower() for k in ("boece", "boethius", "boys", "boiss", "elphinstone", "pension", "salary", "marks", "tyrie", "fyvie", "badius", "montaigu", "erasmus", "ferr", "bellenden", "stewart", "vaus", "galloway", "arthur", "panbride", "dupplin")):
                out.append(f"[P{idx}] {p}")
                shown += len(p)
                if shown > 7500:
                    break

    Path("local/raw/mined_passages.txt").write_text("\n".join(out), encoding="utf-8")
    print("Wrote local/raw/mined_passages.txt")


if __name__ == "__main__":
    main()
