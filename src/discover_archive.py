"""Extract clean, bounded historical chapters from public-domain Internet Archive texts."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from common import clean_ocr_or_archive_text, deterministic_int_id, polite_get, save_jsonl

IA_PAGEID_OFFSET = 2_000_000_000
CACHE_DIR = Path("local/raw/ia_cache")


def ensure_ia_text(ident: str) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{ident}_djvu.txt"
    if not p.exists():
        url = f"https://archive.org/download/{ident}/{ident}_djvu.txt"
        print(f"Downloading {url}...", flush=True)
        resp = polite_get(url, timeout=(5, 45))
        p.write_text(resp.text, encoding="utf-8")
    return p.read_text(encoding="utf-8")


def strip_running_headers(text: str, extra_patterns: list[str]) -> str:
    # Normalize horizontal whitespace first so regex matches reliably
    text = re.sub(r"[ \t]+", " ", text)
    # Remove isolated page-number lines
    text = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", text)
    for pat in extra_patterns:
        text = re.sub(pat, "\n", text, flags=re.IGNORECASE | re.MULTILINE)
    return clean_ocr_or_archive_text(text)


def extract_studies_in_history() -> list[dict[str, Any]]:
    ident = "studiesinhistory00andeuoft"
    raw = re.sub(r"[ \t]+", " ", ensure_ia_text(ident))

    chapters = [
        ("Bishop William Elphinstone", r"BISHOP WILLIAM ELPHINSTONE\.\s+THIS Quatercentenary"),
        ("Hector Boece and the Principals", r"HECTOR BOECE AND THE PRINCIPALS\.\s+THIRTY-EIGHT"),
        ("The Maker of Marischal College", r"THE MAKER OF MARISCHAL COLLEGE\s*:\s*AND HIS"),
        ("The University's Contribution to Philosophy", r"THE UNIVERSITY'S CONTRIBUTION TO\s+PHILOSOPHY\."),
        ("The Historians of Aberdeen", r"THE HISTORIANS\.\s+IT has been remarked"),
        ("Natural Science in the Aberdeen Universities", r"NATURAL SCIENCE IN THE ABERDEEN\s+UNIVERSITIES\."),
        ("New Testament Learning in the Universities", r"NEW TESTAMENT LEARNING IN THE\s+UNIVERSITIES\."),
        ("The Faculty of Law at Aberdeen", r"THE FACULTY OF LAW\.\s+"),
        ("Four Centuries of Medicine in Aberdeen", r"FOUR CENTURIES OF MEDICINE IN\s+ABERDEEN\."),
        ("The Aberdeen University Educator", r"THE ABERDEEN UNIVERSITY EDUCATOR\."),
        ("The Buildings of King's College and Marischal College", r"THE BUILDINGS\.\s+"),
        ("EndMarker", r"COLLECTIONS TOWARDS A BIBLIOGRAPHY"),
    ]

    offsets: list[tuple[str, int]] = []
    for title, pat in chapters:
        matches = [m.start() for m in re.finditer(pat, raw) if m.start() > 6500]
        if not matches:
            raise RuntimeError(f"Could not find marker for {title} in {ident}")
        offsets.append((title, matches[0]))

    header_pats = [
        r"^\s*(?:\d+\s+)?ABERDEEN QUATERCENTENARY STUDIES\.?\s*(?:\d+)?\s*$",
        r"^\s*(?:\d+\s+)?(?:BISHOP WILLIAM ELPHINSTONE|HECTOR BOECE AND THE PRINCIPALS|THE MAKER OF MARISCHAL COLLEGE[^.\n]*|THE UNIVERSITY'S CONTRIBUTION TO PHILOSOPHY|THE HISTORIANS|NATURAL SCIENCE IN THE ABERDEEN UNIVERSITIES|NEW TESTAMENT LEARNING IN THE UNIVERSITIES|THE FACULTY OF LAW|FOUR CENTURIES OF MEDICINE IN ABERDEEN|THE ABERDEEN UNIVERSITY EDUCATOR|THE BUILDINGS)\.?\s*(?:\d+)?\s*$",
    ]

    docs: list[dict[str, Any]] = []
    for i in range(len(offsets) - 1):
        title, start = offsets[i]
        _, end = offsets[i + 1]
        chunk = strip_running_headers(raw[start:end], header_pats)
        chunk = re.sub(r"\n+FROM THE PORTRAIT IN THE POSSESSION OF THE UNIVERSITY\.?$", "", chunk).strip()
        full_title = f"Aberdeen Quatercentenary Studies (1906): {title}"
        docs.append(
            {
                "title": full_title,
                "pageid": deterministic_int_id(IA_PAGEID_OFFSET, f"{ident}:{title}"),
                "text": chunk,
                "source": "internet_archive",
                "url": f"https://archive.org/details/{ident}",
                "book_title": "Studies in the History and Development of the University of Aberdeen (1906)",
            }
        )
    return docs


def extract_bulloch_history() -> list[dict[str, Any]]:
    ident = "historyofunivers00bulluoft"
    raw = re.sub(r"[ \t]+", " ", ensure_ia_text(ident))

    markers = [
        ("I. The Subject in Brief", r"\nI\.\s+THE SUBJECT IN BEIEF\."),
        ("II. The North of Scotland before the University", r"\nII\.\s+THE NORTH OF SCOTLAND BEFORE"),
        ("III. The Founder of the University (William Elphinstone)", r"\nIII\.\s+THE FOUNDER OF THE UNIVERSITY\."),
        ("IV. The Erection of the University of Aberdeen", r"\nIV\.\s+THE EEECTION OF THE UNIVEKSITY\."),
        ("V. The Erection of King's College", r"\nV\.\s+THE ERECTION OF KING'S COLLEGE\."),
        ("VI. King's College Structure", r"\nVI\.\s+KING'S COLLEGE STEUCTUEE\."),
        ("VII. The First Teachers and Curriculum (Hector Boece)", r"\nVII\.\s+THE FIEST TEACHERS AND"),
        ("VIII. The Last of Catholic Rule", r"\nVIII\.\s+THE LAST OF CATHOLIC EULE\."),
        ("IX. The Protestant Reforms", r"\nIX\.\s+THE PROTESTANT REFORMS\."),
    ]
    offsets: list[tuple[str, int]] = []
    for title, pat in markers:
        m = re.search(pat, raw)
        if not m:
            raise RuntimeError(f"Could not find marker {title} in {ident}")
        offsets.append((title, m.start()))

    header_pats = [
        r"^\s*(?:\d+\s+)?THE\s+[A-Z '\.,\-]{5,55}\s*(?:\d+)?\s*$",
        r"^\s*(?:\d+\s+)?A HISTORY OF THE UNIVERSITY OF ABERDEEN\.?\s*(?:\d+)?\s*$",
    ]

    docs: list[dict[str, Any]] = []
    for i in range(len(offsets) - 1):
        title, start = offsets[i]
        _, end = offsets[i + 1]
        chunk = strip_running_headers(raw[start:end], header_pats)
        full_title = f"History of the University of Aberdeen (Bulloch, 1895): {title}"
        docs.append(
            {
                "title": full_title,
                "pageid": deterministic_int_id(IA_PAGEID_OFFSET, f"{ident}:{title}"),
                "text": chunk,
                "source": "internet_archive",
                "url": f"https://archive.org/details/{ident}",
                "book_title": "A History of the University of Aberdeen: 1495-1895 (John Malcolm Bulloch, 1895)",
            }
        )
    return docs


def extract_turnbull_preface() -> list[dict[str, Any]]:
    ident = "buikofcronicliso01boec"
    raw = re.sub(r"[ \t]+", " ", ensure_ia_text(ident))
    start_m = re.search(r"In subniitting the claim", raw)
    end_m = re.search(r"THE BUIK OF THE CRONICLIS OF SCOTLAND,\s+\[Here begynnis", raw)
    if not start_m or not end_m:
        raise RuntimeError("Could not locate Preface bounds in buikofcronicliso01boec")
    chunk = raw[start_m.start() : end_m.start()]
    header_pats = [
        r"^\s*[ivxlcIVXLCn]+\s+PREFACE\.?\s*$",
        r"^\s*PREFACE\.?\s*[ivxlcIVXLCn•\.\s]*$",
        r"^\s*PREFACE\.?\s*$",
    ]
    cleaned = strip_running_headers(chunk, header_pats)
    # Fix one OCR quirk on the opening word
    cleaned = cleaned.replace("In subniitting", "In submitting", 1)
    return [
        {
            "title": "The Buik of the Croniclis of Scotland (1858): Editor's Preface on Hector Boece and Translators",
            "pageid": deterministic_int_id(IA_PAGEID_OFFSET, f"{ident}:preface"),
            "text": cleaned,
            "source": "internet_archive",
            "url": f"https://archive.org/details/{ident}",
            "book_title": "The Buik of the Croniclis of Scotland (ed. William B. Turnbull, 1858)",
        }
    ]


def extract_moir_lives_intro() -> list[dict[str, Any]]:
    ident = "hectorisboetiim00boecgoog"
    raw = re.sub(r"[ \t]+", " ", ensure_ia_text(ident))
    start_m = re.search(r"INTRODUCTION\.\s+It seems probable that Boece", raw)
    end_m = re.search(r"LIST OF ILLUSTRATIONS\.", raw[start_m.start() :] if start_m else raw)
    if not start_m or not end_m:
        raise RuntimeError("Could not locate Introduction bounds in hectorisboetiim00boecgoog")
    chunk = raw[start_m.start() : start_m.start() + end_m.start()]

    header_pats = [
        r"^\s*[ivxlcIVXLC]+\s+INTRODUC[Tn]ION\.?\s*$",
        r"^\s*INTRODUCTION\.?\s*[ivxlcIVXLCa-zA-Z\.\s]{0,12}$",
    ]
    cleaned = strip_running_headers(chunk, header_pats)
    # DjVu OCR for this volume inserted blank lines between single wrapped lines; merge mid-sentence breaks
    cleaned = re.sub(r"(?<![.!?:\"'])\n\n(?=[a-z(,;])", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return [
        {
            "title": "Boece's Lives of the Bishops of Mortlach and Aberdeen (ed. Moir, 1894): Historical Introduction",
            "pageid": deterministic_int_id(IA_PAGEID_OFFSET, f"{ident}:introduction"),
            "text": cleaned,
            "source": "internet_archive",
            "url": f"https://archive.org/details/{ident}",
            "book_title": "Hectoris Boetii Murthlacensium et Aberdonensium Episcoporum Vitae (ed. James Moir, 1894)",
        }
    ]


def main() -> None:
    docs: list[dict[str, Any]] = []
    docs.extend(extract_studies_in_history())
    docs.extend(extract_bulloch_history())
    docs.extend(extract_turnbull_preface())
    docs.extend(extract_moir_lives_intro())

    out_path = Path("local/raw/archive_docs.jsonl")
    save_jsonl(out_path, docs)
    for d in docs:
        print(f"  [IA OK] {d['title']} ({len(d['text'])} chars)", flush=True)
    print(f"Saved {len(docs)} Internet Archive historical chapters to {out_path}", flush=True)


if __name__ == "__main__":
    main()
