"""Probe Wikisource text extraction via action=parse and html.parser."""

from __future__ import annotations

from html.parser import HTMLParser
import re

from common import polite_get


class _WSHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag in ("style", "script", "sup"):
            self._skip_depth += 1
        elif any(
            bad in cls
            for bad in (
                "ws-noexport",
                "headertemplate",
                "footertemplate",
                "mw-editsection",
                "pagenum",
                "reference",
                "sistersitebox",
                "catlinks",
            )
        ):
            self._skip_depth += 1
        elif self._skip_depth > 0:
            self._skip_depth += 1
        elif tag in ("p", "div", "h1", "h2", "h3", "h4", "li", "br", "tr"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in ("p", "h1", "h2", "h3", "h4", "li"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r" *\n *", "\n", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def fetch_wikisource_page(title: str) -> tuple[int, str]:
    resp = polite_get(
        "https://en.wikisource.org/w/api.php",
        params={"action": "parse", "page": title, "prop": "text", "format": "json"},
        verify_robots=False,
    ).json()
    parse = resp["parse"]
    parser = _WSHTMLTextExtractor()
    parser.feed(parse["text"]["*"])
    return int(parse["pageid"]), parser.get_text()


if __name__ == "__main__":
    for t in [
        "1911 Encyclopædia Britannica/Boece, Hector",
        "Dictionary of National Biography, 1885-1900/Boece, Hector",
        "A biographical dictionary of eminent Scotsmen/Boece, Hector",
        "A Short Biographical Dictionary of English Literature/Boece, or Boethius, Hector",
        "Dictionary of National Biography, 1885-1900/Elphinstone, William (1431-1514)",
    ]:
        try:
            pid, txt = fetch_wikisource_page(t)
            print(f"=== {t} (pageid={pid}, len={len(txt)}) ===")
            print(txt[:600])
            print("...\n")
        except Exception as e:
            print(f"ERR {t}: {e}")
