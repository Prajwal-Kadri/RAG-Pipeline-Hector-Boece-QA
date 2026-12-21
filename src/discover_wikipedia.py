"""Harvest Wikipedia articles relevant to Hector Boece, his associates, works, places, and history."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common import clean_mediawiki_extract, load_jsonl, polite_get, save_jsonl

WP_API = "https://en.wikipedia.org/w/api.php"

SEED_TITLES: list[str] = [
    # Core person & family
    "Hector Boece",
    "Panbride",
    "Dundee",
    "High School of Dundee",
    "Dupplin Moor",
    "Battle of Dupplin Moor",
    # Education & institutions
    "University of St Andrews",
    "University of Paris",
    "Collège de Montaigu",
    "University of Aberdeen",
    "King's College, Aberdeen",
    "King's College Chapel, Aberdeen",
    "Old Aberdeen",
    "Aberdeen",
    "St Machar's Cathedral",
    "Mortlach",
    "Tyrie, Aberdeenshire",
    "Fyvie",
    "Kinloss Abbey",
    "Marischal College",
    "Ancient university governance in Scotland",
    "Ancient universities of Scotland",
    # Patrons, friends, colleagues, rivals, successors
    "William Elphinstone",
    "Desiderius Erasmus",
    "Jan Standonck",
    "Noël Béda",
    "James IV of Scotland",
    "James V of Scotland",
    "James III of Scotland",
    "Pope Alexander VI",
    "Gavin Dunbar (bishop of Aberdeen)",
    "Gavin Douglas",
    "John Major (philosopher)",
    "John Bellenden",
    "William Stewart (makar)",
    "Giovanni Ferrerio",
    "George Buchanan",
    "Polydore Vergil",
    "Raphael Holinshed",
    "John Fordun",
    "Walter Bower",
    "Andrew of Wyntoun",
    "John Lesley",
    "Thomas Dempster",
    "Jodocus Badius",
    "Thomas Davidson (printer)",
    "Walter Chepman",
    "Androw Myllar",
    "Alexander Stewart (archbishop of St Andrews)",
    "Patrick Paniter",
    "William Dunbar",
    "David Lyndsay",
    "Robert Lindsay of Pitscottie",
    "Canon Alexander Galloway",
    "William Hay (principal)",
    "John Vaus",
    "James Melville (minister)",
    "Andrew Melville",
    # Works, chronicles & cultural context
    "Chronica Gentis Scotorum",
    "Scotichronicon",
    "Orygynale Cronykil of Scotland",
    "Holinshed's Chronicles",
    "Aberdeen Breviary",
    "Macbeth",
    "Scottish Renaissance",
    "Humanism",
    "Renaissance humanism",
    "Auld Alliance",
    "Treaty of Perpetual Peace",
    "Battle of Flodden",
    "List of principals of the University of Aberdeen",
    "Bishop of Aberdeen",
    "Diocese of Aberdeen",
    "Papal bull",
    # Legendary & historical figures / topics discussed in Boece's Historia
    "Fergus I (mythological king)",
    "Fergus Mór",
    "Legendary kings of Scotland",
    "Scota",
    "Gathelus",
    "Evonium",
    "Stone of Scone",
    "Macbeth, King of Scotland",
    "Duncan I of Scotland",
    "Malcolm III of Scotland",
    "Donald III of Scotland",
    "Lulach",
    "Dub, King of Scotland",
    "Kenneth MacAlpin",
    "Kenneth II of Scotland",
    "Kenneth III of Scotland",
    "Giric",
    "Constantine II of Scotland",
    "Constantine III of Scotland",
    "Saint Margaret of Scotland",
    "David I of Scotland",
    "Banquo",
    "Fleance",
    "Macduff (Macbeth)",
    "Three Witches",
    "Dunsinane Hill",
    "Birnam Wood",
    "Lady Finella",
    "Culdees",
    "Clan Hay",
    "Luncarty",
    "Battle of Luncarty",
    "Battle of Mons Graupius",
    "Aberlemno sculptured stones",
    "Clan Bethune",
    "Learmonth (noble family)",
    "Boudica",
    "Caratacus",
    "Carausius",
    "Mordred",
    "Loch Ness",
    "Barnacle goose myth",
    "Droit du seigneur",
    "Eurasian beaver",
    "Sleuth hound",
    "Battledykes",
    "Nechtan of Aberdeen",
    "Radulf de Lamley",
    "Henry le Chen",
    "Adam de Kald",
    "Boece (Chaucer)",
    "Boethius",
    "Humphrey Lhuyd",
    "John Twyne",
    "Alexander Gardyne",
    "William Camden",
    "Thomas Innes (historian)",
    "Cosmo Innes",
    "Spalding Club",
    "David Irving",
    "Robert Chambers (publisher, born 1802)",
    "John Hill Burton",
]

SEED_CATEGORIES: list[str] = [
    "Category:Principals of the University of Aberdeen",
    "Category:16th-century Scottish historians",
    "Category:16th-century Scottish philosophers",
    "Category:Latin-language Scottish writers",
    "Category:Bishops of Aberdeen",
]

SEARCH_QUERIES: list[str] = [
    '"Hector Boece"',
    '"Scotorum Historia"',
]

EXCLUDE_EXACT = {
    "List of Scots",
    "List of historians",
    "List of non-fiction writers",
    "List of universities in Scotland",
    "Queen Camilla",
    "1465",
    "1536",
    "1460s",
    "1530s",
    "Latin",
    "Boëcé",
}


def get_category_members(category: str, limit: int = 80) -> list[str]:
    resp = polite_get(
        WP_API,
        params={
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "page",
            "cmlimit": min(limit, 500),
            "format": "json",
        },
        min_delay_sec=0.05,
        verify_robots=False,
    ).json()
    return [m["title"] for m in resp.get("query", {}).get("categorymembers", []) if ":" not in m["title"]]


def get_links_from_page(title: str) -> list[str]:
    resp = polite_get(
        WP_API,
        params={
            "action": "query",
            "titles": title,
            "prop": "links",
            "pllimit": "max",
            "plnamespace": 0,
            "format": "json",
        },
        min_delay_sec=0.05,
        verify_robots=False,
    ).json()
    titles: list[str] = []
    for p in resp.get("query", {}).get("pages", {}).values():
        for l in p.get("links", []):
            titles.append(l["title"])
    return titles


def search_wikipedia(query: str, limit: int = 25) -> list[str]:
    resp = polite_get(
        WP_API,
        params={
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
        },
        min_delay_sec=0.05,
        verify_robots=False,
    ).json()
    return [hit["title"] for hit in resp.get("query", {}).get("search", []) if ":" not in hit["title"]]


def fetch_single_extract(title: str) -> dict[str, Any] | None:
    """Fetch a single Wikipedia article cleanly (no continue ambiguity)."""
    resp = polite_get(
        WP_API,
        params={
            "action": "query",
            "titles": title,
            "prop": "extracts|pageprops|info",
            "inprop": "url",
            "explaintext": 1,
            "redirects": 1,
            "format": "json",
        },
        min_delay_sec=0.05,
        verify_robots=False,
    ).json()
    pages = resp.get("query", {}).get("pages", {})
    for pid_str, page in pages.items():
        pid = int(pid_str)
        if pid < 0 or "missing" in page:
            return None
        if "disambiguation" in page.get("pageprops", {}):
            return None
        cleaned = clean_mediawiki_extract(page.get("extract", ""))
        if len(cleaned) < 250:
            return None
        return {
            "title": page["title"],
            "pageid": int(page["pageid"]),
            "text": cleaned,
            "source": "wikipedia",
            "url": page.get("fullurl", f"https://en.wikipedia.org/?curid={page['pageid']}"),
        }
    return None


def main() -> None:
    candidate_titles: dict[str, str] = {}

    for t in SEED_TITLES:
        candidate_titles[t] = "seed"

    for hub in ["Hector Boece"]:
        for link in get_links_from_page(hub):
            if link not in candidate_titles and link not in EXCLUDE_EXACT:
                if any(
                    bad in link
                    for bad in (
                        "(identifier)",
                        "Encyclopædia",
                        "Dictionary of National Biography",
                        "ISBN",
                        "Doi",
                        "Wayback",
                        "OCLC",
                        "ISSN",
                    )
                ):
                    continue
                candidate_titles[link] = f"link:{hub}"

    for cat in SEED_CATEGORIES:
        for member in get_category_members(cat, limit=60):
            if member not in candidate_titles and member not in EXCLUDE_EXACT:
                candidate_titles[member] = f"cat:{cat}"

    for q in SEARCH_QUERIES:
        for hit in search_wikipedia(q, limit=25):
            if hit not in candidate_titles and hit not in EXCLUDE_EXACT and "(disambiguation)" not in hit:
                candidate_titles[hit] = f"search:{q}"

    filtered_titles = [t for t in candidate_titles if t not in EXCLUDE_EXACT]
    print(f"Total unique Wikipedia candidate titles: {len(filtered_titles)}", flush=True)

    out_path = Path("local/raw/wikipedia_docs.jsonl")
    deduped: dict[int, dict[str, Any]] = {}
    seen_titles: set[str] = set()
    if out_path.exists():
        for row in load_jsonl(out_path):
            deduped[row["pageid"]] = row
            seen_titles.add(row["title"])
        print(f"Loaded {len(deduped)} cached Wikipedia articles", flush=True)

    for idx, title in enumerate(filtered_titles, 1):
        if title in seen_titles:
            continue
        try:
            doc = fetch_single_extract(title)
            if doc and doc["pageid"] not in deduped:
                doc["discovery_reason"] = candidate_titles.get(title, "seed")
                deduped[doc["pageid"]] = doc
                seen_titles.add(doc["title"])
        except Exception as exc:
            print(f"  [WARN] Failed {title}: {exc}", flush=True)
        if idx % 10 == 0 or idx == len(filtered_titles):
            print(f"  Progress: {idx}/{len(filtered_titles)} checked, {len(deduped)} saved", flush=True)
        if idx % 25 == 0 or idx == len(filtered_titles):
            save_jsonl(out_path, sorted(deduped.values(), key=lambda x: x["title"]))

    final_docs = sorted(deduped.values(), key=lambda x: x["title"])
    save_jsonl(out_path, final_docs)
    print(f"Done! Saved {len(final_docs)} cleaned Wikipedia articles to {out_path}", flush=True)


if __name__ == "__main__":
    main()
