from __future__ import annotations

"""
Thin client for the arXiv Atom API (free, keyless; arXiv asks for <= 1 request / 3 s).

Used by the nightly ingestion job (ingestion/fetch_recent.py) and by the agent's
`arxiv_search` tool, which fetches papers outside the sampled corpus live. Entries
are mapped to the same dict shape `ingestion.loader.parse_record` produces, with
`published_at` from Atom `<published>` (= v1 submission time), never `<updated>`.
"""
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import httpx

ARXIV_API = "https://export.arxiv.org/api/query"
_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def _arxiv_id(entry_id: str) -> str:
    # "http://arxiv.org/abs/2106.09685v2" -> "2106.09685"
    tail = entry_id.rsplit("/", 1)[-1]
    return tail.split("v")[0] if "v" in tail and tail.rsplit("v", 1)[-1].isdigit() else tail


def _dt(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def parse_atom(xml: str) -> list[dict]:
    """Atom feed text -> list of paper dicts (loader shape)."""
    root = ET.fromstring(xml)
    out = []
    for e in root.findall("a:entry", _NS):
        entry_id = e.findtext("a:id", default="", namespaces=_NS)
        if not entry_id:
            continue
        out.append({
            "arxiv_id": _arxiv_id(entry_id),
            "title": " ".join((e.findtext("a:title", default="", namespaces=_NS)).split()),
            "authors": [" ".join((a.findtext("a:name", default="", namespaces=_NS)).split())
                        for a in e.findall("a:author", _NS)],
            "categories": [c.get("term", "") for c in e.findall("a:category", _NS) if c.get("term")],
            "abstract": " ".join((e.findtext("a:summary", default="", namespaces=_NS)).split()),
            "published_at": _dt(e.findtext("a:published", namespaces=_NS)),
            "updated_at": _dt(e.findtext("a:updated", namespaces=_NS)),
        })
    return out


def query(search: str, max_results: int = 100, start: int = 0, timeout: float = 30.0,
          retries: int = 0) -> list[dict]:
    """One arXiv API call. `search` uses arXiv query syntax, e.g. 'cat:cs.LG AND submittedDate:[... TO ...]'.

    `retries` > 0 backs off (10s, 30s, 90s...) on 429/503 and timeouts, which arXiv returns
    intermittently to shared CI runner IPs. Off by default: the agent's live tool
    must not stall a chat request for minutes.
    """
    params = {
        "search_query": search,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    for attempt in range(retries + 1):
        try:
            resp = httpx.get(ARXIV_API, params=params, timeout=timeout, follow_redirects=True)
        except httpx.TransportError:  # ReadTimeout etc.; arXiv stalls as often as it 429s
            if attempt == retries:
                raise
            time.sleep(10 * 3 ** attempt)
            continue
        if resp.status_code not in (429, 503) or attempt == retries:
            break
        time.sleep(10 * 3 ** attempt)
    resp.raise_for_status()
    return parse_atom(resp.text)


def submitted_window(categories: list[str], since: datetime, until: datetime) -> str:
    cats = " OR ".join(f"cat:{c}" for c in categories)
    fmt = "%Y%m%d%H%M"
    return f"({cats}) AND submittedDate:[{since.strftime(fmt)} TO {until.strftime(fmt)}]"
