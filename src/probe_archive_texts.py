"""Check Internet Archive items for clean OCR chapters about Hector Boece & Aberdeen."""

from __future__ import annotations

from common import polite_get


def search_extra() -> None:
    for q in [
        '("Lives of Scottish Writers" AND "Irving") AND mediatype:texts',
        '("Murthlacensium" OR "Fasti Aberdonenses") AND mediatype:texts',
        '("Chronicles of Scotland" AND "Bellenden") AND mediatype:texts',
    ]:
        resp = polite_get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": q,
                "fl[]": ["identifier", "title", "creator", "year", "downloads"],
                "sort[]": "downloads desc",
                "rows": 8,
                "output": "json",
            },
        ).json()
        print("QUERY:", q)
        for doc in resp.get("response", {}).get("docs", []):
            print(" ", doc.get("identifier"), "|", doc.get("year"), "|", doc.get("title"))


def inspect_toc(ident: str, txt_name: str) -> None:
    url = f"https://archive.org/download/{ident}/{txt_name}"
    resp = polite_get(url, timeout=(5, 30))
    txt = resp.text
    print(f"\n=== {ident} ({len(txt)} chars) ===")
    print(txt[:3500])


if __name__ == "__main__":
    search_extra()
    inspect_toc("studiesinhistory00andeuoft", "studiesinhistory00andeuoft_djvu.txt")
