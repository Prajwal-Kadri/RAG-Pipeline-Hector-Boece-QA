"""Search Internet Archive for additional clean public-domain Aberdeen & Boece histories."""

from __future__ import annotations

from common import polite_get


def main() -> None:
    queries = [
        '("Universities of Aberdeen" AND "Rait") AND mediatype:texts',
        '("History of the University of Aberdeen" AND "Bulloch") AND mediatype:texts',
        '("Sketches of early Scotch history" AND "Innes") AND mediatype:texts',
        '("Hector Boece" AND "Irving") AND mediatype:texts',
        '("History of Scotland" AND "Boece" AND "Burton") AND mediatype:texts',
    ]
    for q in queries:
        r = polite_get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": q,
                "fl[]": ["identifier", "title", "year", "downloads"],
                "sort[]": "downloads desc",
                "rows": 5,
                "output": "json",
            },
        ).json()
        print("Q:", q)
        for d in r.get("response", {}).get("docs", []):
            ident = d["identifier"]
            meta = polite_get(f"https://archive.org/metadata/{ident}/files").json()
            txts = [f["name"] for f in meta.get("result", []) if f["name"].endswith("_djvu.txt")]
            print(" ", ident, "|", d.get("year"), "| dl=", d.get("downloads"), "|", str(d.get("title"))[:60], "|", txts[:1])


if __name__ == "__main__":
    main()
