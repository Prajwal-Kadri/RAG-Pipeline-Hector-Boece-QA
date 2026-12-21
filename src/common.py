"""Shared utilities for polite HTTP fetching, robots.txt checking, and text cleaning."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import time
import urllib.robotparser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
import urllib3.util.connection as urllib3_cn
from urllib3.util.retry import Retry

# Avoid 50s Windows IPv6 connection timeout before IPv4 fallback
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

USER_AGENT = (
    "CMU-11697-QA-CorpusBuilder/1.0 "
    "(Academic RAG research for Hector Boece; polite rate-limited bot)"
)

_SESSION: requests.Session | None = None
_ROBOTS_CACHE: dict[str, urllib.robotparser.RobotFileParser] = {}
_LAST_REQUEST_TIME: dict[str, float] = {}


def get_session() -> requests.Session:
    """Return a shared requests Session with retry/backoff and User-Agent."""
    global _SESSION
    if _SESSION is None:
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT})
        retries = Retry(
            total=2,
            backoff_factor=0.2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"],
        )
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _SESSION = session
    return _SESSION


def check_robots_allowed(url: str, user_agent: str = USER_AGENT) -> bool:
    """Verify via robots.txt that fetching `url` is allowed."""
    parsed = urlparse(url)
    base = f"{parsed.scheme}://{parsed.netloc}"
    if base not in _ROBOTS_CACHE:
        rp = urllib.robotparser.RobotFileParser()
        robots_url = f"{base}/robots.txt"
        try:
            resp = get_session().get(robots_url, timeout=15)
            if resp.status_code == 200:
                rp.parse(resp.text.splitlines())
            elif resp.status_code in (401, 403):
                rp.disallow_all = True
            else:
                rp.allow_all = True
        except requests.RequestException:
            rp.disallow_all = True
        _ROBOTS_CACHE[base] = rp
    return _ROBOTS_CACHE[base].can_fetch(user_agent, url)


def polite_get(
    url: str,
    params: dict[str, Any] | None = None,
    min_delay_sec: float = 0.25,
    timeout: int | tuple[int, int] = (3, 6),
    verify_robots: bool = True,
) -> requests.Response:
    """Rate-limited GET request that honors robots.txt."""
    if verify_robots and not check_robots_allowed(url):
        raise PermissionError(f"robots.txt disallows fetching {url}")

    host = urlparse(url).netloc
    now = time.monotonic()
    elapsed = now - _LAST_REQUEST_TIME.get(host, 0.0)
    if elapsed < min_delay_sec:
        time.sleep(min_delay_sec - elapsed)

    resp = get_session().get(url, params=params, timeout=timeout)
    _LAST_REQUEST_TIME[host] = time.monotonic()
    resp.raise_for_status()
    return resp


def clean_mediawiki_extract(text: str) -> str:
    """Normalize MediaWiki `explaintext` output into clean plain text."""
    if not text:
        return ""

    # Convert `== Heading ==` lines to plain `Heading` lines (like wiki-corpus-v1)
    lines = text.splitlines()
    cleaned_lines: list[str] = []
    skip_trailing_sections = {
        "see also",
        "references",
        "external links",
        "notes",
        "further reading",
        "sources",
        "bibliography",
        "citations",
    }

    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s*={2,6}\s*(.+?)\s*={2,6}\s*$", line)
        if m:
            heading = m.group(1).strip()
            if heading.lower() in skip_trailing_sections:
                # Check if remaining content until next top-level heading is empty or just links/refs
                # For Wikipedia explaintext, References/External links/See also are usually empty or trailing
                j = i + 1
                has_substantive_prose = False
                while j < len(lines):
                    nxt = lines[j].strip()
                    if re.match(r"^\s*={2}\s*(.+?)\s*={2}\s*$", lines[j]):
                        break
                    if len(nxt) > 120 and not nxt.startswith(("http", "*", "^", "ISBN")):
                        has_substantive_prose = True
                    j += 1
                if not has_substantive_prose:
                    i = j
                    continue
            cleaned_lines.append(heading)
        else:
            cleaned_lines.append(line.rstrip())
        i += 1

    out = "\n".join(cleaned_lines)
    # Remove bracketed footnote/citation remnants like [1], [2], [citation needed]
    out = re.sub(r"\[\s*(?:\d+|citation needed|note \d+|clarification needed)\s*\]", "", out)
    # Collapse 3+ newlines to 2
    out = re.sub(r"\n{3,}", "\n\n", out)
    # Collapse repeated spaces inside lines
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def clean_ocr_or_archive_text(text: str) -> str:
    """Clean OCR / scanned public-archive text conservatively without altering facts."""
    if not text:
        return ""
    # Fix soft hyphens across line breaks from OCR
    text = re.sub(r"-\s*\r?\n\s*", "", text)
    # Normalize CRLF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse single linebreaks inside paragraphs into spaces, keep blank-line paragraph breaks
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned_paras: list[str] = []
    for p in paragraphs:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        if joined:
            cleaned_paras.append(joined)
    return "\n\n".join(cleaned_paras).strip()


def deterministic_int_id(namespace_prefix: int, key: str) -> int:
    """Generate a deterministic positive int64 ID in a distinct namespace range."""
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    return namespace_prefix + int(digest, 16)


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
