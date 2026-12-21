"""Probe Internet Archive public-domain texts mentioning Hector Boece."""

from __future__ import annotations

from common import polite_get


def main() -> None:
    queries = [
        '("Hector Boece" OR "Boethius, Hector") AND mediatype:texts AND language:(eng OR English)',
        '("University of Aberdeen" AND "Elphinstone" AND "Boece") AND mediatype:texts AND language:(eng OR English)',
    ]
    seen = set()
    for q in queries:
        resp = polite_get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": q,
                "fl[]": ["identifier", "title", "creator", "year", "downloads"],
                "sort[]": "downloads desc",
                "rows": 25,
                "page": 1,
                "output": "json",
            },
        ).json()
        for doc in resp.get("response", {}).get("docs", []):
            ident = doc["identifier"]
            if ident in seen:
                continue
            seen.add(ident)
            # Check metadata for _djvu.txt availability
            meta = polite_get(f"https://archive.org/metadata/{ident}/files").json()
            txt_files = [
                f["name"]
                for f in meta.get("result", [])
                if f["name"].endswith("_djvu.txt") or f["name"].endswith(".txt")
            ]
            print(
                f"{ident} | {doc.get('year')} | dl={doc.get('downloads')} | "
                f"title={str(doc.get('title'))[:65]} | txt={txt_files[:2]}"
            )


if __name__ == "__main__":
    main()
