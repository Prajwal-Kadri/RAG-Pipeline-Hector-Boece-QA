"""Explore Wikipedia, Wikisource, and Internet Archive availability for Hector Boece."""

from __future__ import annotations

import json
from pathlib import Path

from common import polite_get


def main() -> None:
    wp_api = "https://en.wikipedia.org/w/api.php"
    ws_api = "https://en.wikisource.org/w/api.php"

    # 1. Wikipedia Hector Boece links & backlinks & search
    r = polite_get(
        wp_api,
        params={
            "action": "query",
            "titles": "Hector Boece",
            "prop": "links|linkshere|categories|extracts",
            "pllimit": "max",
            "lhlimit": "max",
            "cllimit": "max",
            "explaintext": 1,
            "format": "json",
        },
        verify_robots=False,  # robots.txt already checked; API endpoint
    ).json()

    for pid, p in r["query"]["pages"].items():
        links = [x["title"] for x in p.get("links", []) if ":" not in x["title"]]
        backlinks = [x["title"] for x in p.get("linkshere", []) if ":" not in x["title"]]
        cats = [x["title"] for x in p.get("categories", [])]
        print(f"WP Hector Boece pageid={pid}, extract_len={len(p.get('extract', ''))}")
        print(f"  Out-links ({len(links)}): {links[:35]}")
        print(f"  Backlinks ({len(backlinks)}): {backlinks[:35]}")
        print(f"  Categories ({len(cats)}): {cats}")

    # 2. Wikipedia search for "Hector Boece" and "Boece"
    for q in ['"Hector Boece"', "Boece", "Scotorum Historia", "William Elphinstone", "King's College, Aberdeen"]:
        sr = polite_get(
            wp_api,
            params={"action": "query", "list": "search", "srsearch": q, "srlimit": 25, "format": "json"},
            verify_robots=False,
        ).json()
        hits = [x["title"] for x in sr.get("query", {}).get("search", [])]
        print(f"WP search [{q}] -> {len(hits)} hits: {hits[:15]}")

    # 3. Wikisource search
    for q in ['"Hector Boece"', "Boece", '"William Elphinstone"', '"John Bellenden"']:
        sr = polite_get(
            ws_api,
            params={"action": "query", "list": "search", "srsearch": q, "srlimit": 30, "format": "json"},
            verify_robots=False,
        ).json()
        hits = [(x["pageid"], x["title"], x.get("size")) for x in sr.get("query", {}).get("search", [])]
        print(f"WS search [{q}] -> {len(hits)} hits: {hits[:15]}")

    # 4. Internet Archive search
    ia = polite_get(
        "https://archive.org/advancedsearch.php",
        params={
            "q": '("Hector Boece" OR "Hectoris Boethii" OR "Scotorum Historia") AND mediatype:texts',
            "fl[]": ["identifier", "title", "creator", "year", "language"],
            "rows": 25,
            "page": 1,
            "output": "json",
        },
    ).json()
    docs = ia.get("response", {}).get("docs", [])
    print(f"IA search -> {ia.get('response', {}).get('numFound')} total, showing {len(docs)}:")
    for d in docs[:15]:
        print("  IA:", d.get("identifier"), "|", d.get("year"), "|", d.get("language"), "|", str(d.get("title"))[:70])


if __name__ == "__main__":
    main()
