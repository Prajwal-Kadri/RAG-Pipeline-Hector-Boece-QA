"""Harvest biographical, encyclopedic, and historical texts from English Wikisource."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

from common import load_jsonl, polite_get, save_jsonl

WS_API = "https://en.wikisource.org/w/api.php"
WS_PAGEID_OFFSET = 1_000_000_000

# Curated high-value Wikisource entries covering Hector Boece and linked people/works/places
CURATED_WS_TITLES: list[str] = [
    # Hector Boece directly
    "1911 Encyclopædia Britannica/Boece, Hector",
    "Dictionary of National Biography, 1885-1900/Boece, Hector",
    "A biographical dictionary of eminent Scotsmen/Boece, Hector",
    "A Short Biographical Dictionary of English Literature/Boece, or Boethius, Hector",
    "Catholic Encyclopedia (1913)/Hector Boece",
    "The New International Encyclopædia/Boece, Hector",
    "Encyclopædia Britannica, Ninth Edition/Hector Boece",
    # Patrons, colleagues, translators, chroniclers, rivals
    "Dictionary of National Biography, 1885-1900/Elphinstone, William (1431-1514)",
    "1911 Encyclopædia Britannica/Elphinstone, William",
    "Encyclopædia Britannica, Ninth Edition/William Elphinstone",
    "Catholic Encyclopedia (1913)/William Elphinstone",
    "Dictionary of National Biography, 1885-1900/Bellenden, John (fl.1533-1587)",
    "1911 Encyclopædia Britannica/Bellenden, John",
    "Catholic Encyclopedia (1913)/John Bellenden",
    "A biographical dictionary of eminent Scotsmen/Bellenden, John",
    "Dictionary of National Biography, 1885-1900/Stewart, William (1481?-1550?)",
    "A biographical dictionary of eminent Scotsmen/Stewart, William",
    "Dictionary of National Biography, 1885-1900/Major, John (1469-1550)",
    "1911 Encyclopædia Britannica/Major, John",
    "Catholic Encyclopedia (1913)/John Major",
    "A biographical dictionary of eminent Scotsmen/Major, John",
    "Dictionary of National Biography, 1885-1900/Buchanan, George (1506-1582)",
    "1911 Encyclopædia Britannica/Buchanan, George",
    "A biographical dictionary of eminent Scotsmen/Buchanan, George",
    "Dictionary of National Biography, 1885-1900/Fordun, John",
    "1911 Encyclopædia Britannica/Fordun, John of",
    "Catholic Encyclopedia (1913)/John of Fordun",
    "Dictionary of National Biography, 1885-1900/Bower, Walter",
    "1911 Encyclopædia Britannica/Bower, Walter",
    "Dictionary of National Biography, 1885-1900/Wyntoun, Andrew of",
    "1911 Encyclopædia Britannica/Wyntoun, Andrew of",
    "Dictionary of National Biography, 1885-1900/Leslie, John (1527-1596)",
    "1911 Encyclopædia Britannica/Lesley, John",
    "Dictionary of National Biography, 1885-1900/Dempster, Thomas",
    "1911 Encyclopædia Britannica/Dempster, Thomas",
    "1911 Encyclopædia Britannica/Holinshed, Raphael",
    "Dictionary of National Biography, 1885-1900/Holinshed, Raphael",
    "1911 Encyclopædia Britannica/Vergil, Polydore",
    "Dictionary of National Biography, 1885-1900/Vergil, Polydore",
    "1911 Encyclopædia Britannica/Erasmus, Desiderius",
    "Catholic Encyclopedia (1913)/Desiderius Erasmus",
    "Dictionary of National Biography, 1885-1900/Dunbar, Gavin (d.1532)",
    "Dictionary of National Biography, 1885-1900/Douglas, Gavin",
    "1911 Encyclopædia Britannica/Douglas, Gavin",
    "Dictionary of National Biography, 1885-1900/Dunbar, William (1465?-1530?)",
    "Dictionary of National Biography, 1885-1900/Lindsay, David (1490-1555)",
    "Dictionary of National Biography, 1885-1900/Lindsay, Robert",
    "Dictionary of National Biography, 1885-1900/Stewart, Alexander (1493?-1513)",
    "Dictionary of National Biography, 1885-1900/Paniter, Patrick",
    "Dictionary of National Biography, 1885-1900/Vaus, John",
    "Dictionary of National Biography, 1885-1900/Galloway, Alexander",
    "Dictionary of National Biography, 1885-1900/Myllar, Androw",
    "Dictionary of National Biography, 1885-1900/Chepman, Walter",
    "Dictionary of National Biography, 1885-1900/Innes, Thomas",
    "1911 Encyclopædia Britannica/Innes, Thomas",
    "Dictionary of National Biography, 1885-1900/Innes, Cosmo",
    "Dictionary of National Biography, 1885-1900/Irving, David",
    "Dictionary of National Biography, 1885-1900/Turnbull, William Barclay David Donald",
    # Places, institutions, kings, legendary figures
    "Catholic Encyclopedia (1913)/University of Aberdeen",
    "Catholic Encyclopedia (1913)/Aberdeen Breviary",
    "Catholic Encyclopedia (1913)/Ancient Diocese of Aberdeen",
    "1911 Encyclopædia Britannica/Aberdeen (city)",
    "1911 Encyclopædia Britannica/Aberdeen University",
    "1911 Encyclopædia Britannica/Dundee",
    "1911 Encyclopædia Britannica/St Andrews",
    "1911 Encyclopædia Britannica/James IV. of Scotland",
    "1911 Encyclopædia Britannica/James V. of Scotland",
    "Dictionary of National Biography, 1885-1900/James IV of Scotland",
    "Dictionary of National Biography, 1885-1900/James V of Scotland",
    "Dictionary of National Biography, 1885-1900/Macbeth (d.1057)",
    "1911 Encyclopædia Britannica/Macbeth",
    "The New International Encyclopædia/Banquo",
    "Dictionary of National Biography, 1885-1900/Duncan I",
    "Dictionary of National Biography, 1885-1900/Malcolm III",
    "Dictionary of National Biography, 1885-1900/Fergus I",
    "Dictionary of National Biography, 1885-1900/Cheyne, Henry",
    "Dictionary of National Biography, 1885-1900/Nectan",
    "1911 Encyclopædia Britannica/Culdees",
    "1911 Encyclopædia Britannica/Flodden",
]


class _WSHTMLTextExtractor(HTMLParser):
    """Extract clean prose from Wikisource parsed HTML, skipping chrome and metadata."""

    SKIP_CLASSES = (
        "ws-noexport",
        "headertemplate",
        "footertemplate",
        "mw-editsection",
        "pagenum",
        "reference",
        "sistersitebox",
        "catlinks",
        "noprint",
        "mw-empty-elt",
        "plainlinks",
    )

    def __init__(self) -> None:
        super().__init__()
        self._skip_stack: list[str] = []
        self._in_pre = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_stack:
            self._skip_stack.append(tag)
            return
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag in ("style", "script", "sup") or any(bad in cls for bad in self.SKIP_CLASSES):
            self._skip_stack.append(tag)
            return
        if tag in ("p", "h1", "h2", "h3", "h4", "li", "blockquote"):
            self._parts.append("\n\n")
        elif tag == "br":
            self._parts.append(" ")
        elif tag == "tr":
            self._parts.append("\n")
        elif tag in ("td", "th"):
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_stack:
            self._skip_stack.pop()
            return
        if tag in ("p", "h1", "h2", "h3", "h4", "li", "blockquote"):
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_stack:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        # Re-join line wraps within paragraphs (single newline inside paragraph -> space)
        paragraphs = re.split(r"\n{2,}", raw)
        cleaned_paras: list[str] = []
        for p in paragraphs:
            # Fix hyphenated line-wraps like "uni-\nversity"
            p = re.sub(r"-\s*\n\s*", "", p)
            p = p.replace("\n", " ")
            p = re.sub(r"\s{2,}", " ", p).strip()
            # Drop Wikisource UI remnants
            if not p or p.startswith(("Retrieved from", "↑", "This article incorporates text from")):
                continue
            cleaned_paras.append(p)
        return "\n\n".join(cleaned_paras).strip()


def fetch_ws_page(title: str) -> dict[str, Any] | None:
    resp = polite_get(
        WS_API,
        params={
            "action": "parse",
            "page": title,
            "prop": "text|displaytitle",
            "redirects": 1,
            "format": "json",
        },
        verify_robots=False,
    ).json()
    if "error" in resp or "parse" not in resp:
        return None
    parse = resp["parse"]
    parser = _WSHTMLTextExtractor()
    parser.feed(parse["text"]["*"])
    text = parser.get_text()
    if len(text) < 250:
        return None
    ws_pid = int(parse["pageid"])
    canonical_title = parse["title"]
    return {
        "title": f"Wikisource: {canonical_title}",
        "pageid": WS_PAGEID_OFFSET + ws_pid,
        "ws_pageid": ws_pid,
        "text": text,
        "source": "wikisource",
        "url": f"https://en.wikisource.org/wiki/{quote(canonical_title.replace(' ', '_'))}",
    }


def search_ws_relevant(query: str, limit: int = 30) -> list[str]:
    resp = polite_get(
        WS_API,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
        },
        verify_robots=False,
    ).json()
    titles: list[str] = []
    for hit in resp.get("query", {}).get("search", []):
        t = hit["title"]
        # Skip huge multi-article volume dumps, poems unrelated to Boece, or non-relevant surnames
        if any(bad in t for bad in ("/Vol ", "Volume ", "Emerson", "Alumni Oxonienses", "Naval Biographical")):
            continue
        if any(
            prefix in t
            for prefix in (
                "1911 Encyclopædia Britannica/",
                "Dictionary of National Biography, 1885-1900/",
                "A biographical dictionary of eminent Scotsmen/",
                "Catholic Encyclopedia (1913)/",
                "A Short Biographical Dictionary of English Literature/",
                "Encyclopædia Britannica, Ninth Edition/",
                "The New International Encyclopædia/",
            )
        ):
            titles.append(t)
    return titles


def main() -> None:
    candidate_titles: list[str] = list(dict.fromkeys(CURATED_WS_TITLES))
    for q in ['"Hector Boece"', '"Scotorum Historia"', '"William Elphinstone"', '"King\'s College, Aberdeen"']:
        print(f"Searching Wikisource for {q}...", flush=True)
        for hit in search_ws_relevant(q):
            if hit not in candidate_titles:
                candidate_titles.append(hit)

    print(f"Fetching {len(candidate_titles)} Wikisource candidate pages...", flush=True)
    out_path = Path("local/raw/wikisource_docs.jsonl")
    deduped: dict[int, dict[str, Any]] = {}
    seen_raw_titles: set[str] = set()
    if out_path.exists():
        for row in load_jsonl(out_path):
            deduped[row["pageid"]] = row
            seen_raw_titles.add(row["title"].removeprefix("Wikisource: "))
        print(f"Loaded {len(deduped)} cached Wikisource docs", flush=True)

    for idx, t in enumerate(candidate_titles, 1):
        if t in seen_raw_titles:
            continue
        try:
            doc = fetch_ws_page(t)
            if doc and doc["pageid"] not in deduped:
                deduped[doc["pageid"]] = doc
                seen_raw_titles.add(t)
                print(f"  [{idx}/{len(candidate_titles)}] [OK] {doc['title']} ({len(doc['text'])} chars)", flush=True)
        except Exception as exc:
            print(f"  [{idx}/{len(candidate_titles)}] [WARN] {t}: {exc}", flush=True)
        if idx % 10 == 0 or idx == len(candidate_titles):
            save_jsonl(out_path, sorted(deduped.values(), key=lambda x: x["title"]))

    docs = sorted(deduped.values(), key=lambda x: x["title"])
    save_jsonl(out_path, docs)
    print(f"Saved {len(docs)} Wikisource documents to {out_path}", flush=True)


if __name__ == "__main__":
    main()
