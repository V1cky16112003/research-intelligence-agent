from __future__ import annotations

"""
Fetch citation counts for arXiv papers from Semantic Scholar into a CSV.

The Kaggle snapshot carries no citation data, so "most-cited per year" needs an
external signal. This streams the snapshot once, collects CS-4 arXiv IDs in the
year range, and asks the Semantic Scholar Graph API batch endpoint (500 IDs per
call) for `citationCount`. Output is appended as each batch returns, and IDs
already in the CSV are skipped on restart, so an interrupted run resumes.

Rate limits: keyless is 100 requests / 5 min (~5.5 h for 2016-2024); a free API
key (S2_API_KEY env var) allows 1 request/s (~11 min).

Usage:
    PYTHONPATH=. python -m ingestion.fetch_citations \\
        --file ~/datasets/arxiv-2026-11/arxiv-metadata-oai-snapshot.json \\
        --out citations.csv --min-year 2016 --max-year 2024 \\
        --categories cs.LG,cs.AI,cs.CL,cs.CV
"""
import argparse
import csv
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

import httpx

from ingestion.loader import parse_published_at

logger = logging.getLogger(__name__)

S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
OPENALEX_URL = "https://api.openalex.org/works"
BATCH = 500
OPENALEX_BATCH = 100  # OpenAlex caps an OR-filter and per_page at 100 values per request
OPENALEX_PAUSE = 0.1  # seconds between sub-requests (~10 req/s; a free key allows 30, keyless 10)


def collect_ids(file: Path, categories: set[str], min_year: int, max_year: int) -> list[tuple[str, int]]:
    """(arxiv_id, year) for every paper in the category set and year window."""
    out = []
    with open(file, encoding="utf-8") as f:
        for line in f:
            if '"cs.' not in line:
                continue
            rec = json.loads(line)
            if not categories & set(rec.get("categories", "").split()):
                continue
            dt = parse_published_at(rec)
            if dt and min_year <= dt.year <= max_year:
                out.append((rec["id"], dt.year))
    return out


def fetch_batch(client: httpx.Client, ids: list[str], max_tries: int = 6) -> dict[str, int]:
    """arxiv_id -> citationCount for one batch; unknown IDs map to 0."""
    body = {"ids": [f"ARXIV:{i}" for i in ids]}
    for attempt in range(max_tries):
        try:
            resp = client.post(S2_BATCH_URL, params={"fields": "citationCount"}, json=body)
            if resp.status_code == 200:
                data = resp.json()
                return {i: (p or {}).get("citationCount") or 0 for i, p in zip(ids, data)}
            why = f"HTTP {resp.status_code}"
        except httpx.HTTPError as e:  # connection resets, timeouts: retry like a 5xx
            why = type(e).__name__
        wait = min(2 ** attempt * 5, 120)
        logger.warning("S2 %s on batch (attempt %d), sleeping %ds", why, attempt + 1, wait)
        time.sleep(wait)
    raise RuntimeError(f"Semantic Scholar kept failing after {max_tries} tries")


_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+?)(?:v\d+)?(?:\.pdf)?$", re.I)


def _arxiv_keys(work: dict) -> set[str]:
    """arXiv IDs a returned OpenAlex work stands for.

    The `doi` field is the arXiv DataCite DOI only for preprint-only works. Once a
    paper is published OpenAlex merges the versions and `doi` becomes the journal DOI
    (10.1007/...), with the arXiv link surviving only in `locations`. Keying on `doi`
    alone stored 0 for most well-cited papers (found 2026-12-02: 58 of 60 sampled
    "zero" papers had 4-1717 citations), so read both.
    """
    keys = set()
    doi = (work.get("doi") or "").lower()
    if "arxiv." in doi:
        keys.add(doi.rsplit("arxiv.", 1)[-1])
    for loc in work.get("locations") or []:
        for url in (loc.get("landing_page_url"), loc.get("pdf_url")):
            m = _ARXIV_URL.search(url or "")
            if m:
                keys.add(m.group(1))
    return keys


def fetch_batch_openalex(client: httpx.Client, ids: list[str], max_tries: int = 6) -> dict[str, int]:
    """arxiv_id -> cited_by_count via OpenAlex, matched on the arXiv DOI filter.

    Results are mapped back with `_arxiv_keys`. IDs OpenAlex does not know map to 0.
    """
    out: dict[str, int] = {i: 0 for i in ids}
    for start in range(0, len(ids), OPENALEX_BATCH):
        part = ids[start:start + OPENALEX_BATCH]
        dois = "|".join(f"https://doi.org/10.48550/arXiv.{i}" for i in part)
        params = {"filter": f"doi:{dois}", "select": "doi,cited_by_count,locations", "per-page": OPENALEX_BATCH}
        for attempt in range(max_tries):
            try:
                resp = client.get(OPENALEX_URL, params=params)
                if resp.status_code == 200:
                    for w in resp.json().get("results", []):
                        for key in _arxiv_keys(w) & out.keys():
                            out[key] = max(out[key], w.get("cited_by_count") or 0)
                    # Pace the 50-ID sub-requests: ten back-to-back per outer batch
                    # exceeded OpenAlex's ~10 req/s and ended runs in repeated 429s.
                    time.sleep(OPENALEX_PAUSE)
                    break
                # Daily budget spent / key not yet activated: backing off cannot help,
                # and six retries per batch just burned ~4.5 min each. Fail fast.
                if resp.status_code in (403, 429) and (
                    "budget" in resp.text or "not_activated" in resp.text
                ):
                    raise RuntimeError(f"OpenAlex refused: HTTP {resp.status_code} {resp.text[:160]}")
                why = f"HTTP {resp.status_code}"
            except httpx.HTTPError as e:
                why = type(e).__name__
            wait = min(2 ** attempt * 5, 120)
            logger.warning("OpenAlex %s (attempt %d), sleeping %ds", why, attempt + 1, wait)
            time.sleep(wait)
        else:
            raise RuntimeError(f"OpenAlex kept failing after {max_tries} tries")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch citation counts from Semantic Scholar")
    p.add_argument("--file", required=True)
    p.add_argument("--out", default="citations.csv")
    p.add_argument("--min-year", type=int, default=2016)
    p.add_argument("--max-year", type=int, default=2024)
    p.add_argument("--categories", default="cs.LG,cs.AI,cs.CL,cs.CV")
    p.add_argument("--sleep", type=float, help="Seconds between batches (default 1.1 with S2_API_KEY, 3.1 without)")
    p.add_argument("--source", choices=["openalex", "s2"], default="openalex",
                   help="openalex (default: keyless, fast) or s2 (Semantic Scholar; needs S2_API_KEY to be usable)")
    p.add_argument("--redo-zeros", action="store_true",
                   help="re-fetch only rows whose count is 0 into <out>.redo.csv (resumable), then merge into <out> "
                        "after saving <out>.bak.csv. Repairs the pre-2026-12-02 journal-DOI mismatch.")
    args = p.parse_args()

    cats = set(args.categories.split(","))
    out = Path(args.out)
    existing: dict[str, tuple[str, str]] = {}
    if out.exists():
        with open(out, newline="") as f:
            existing = {row["arxiv_id"]: (row["year"], row["citation_count"]) for row in csv.DictReader(f)}

    sink = out
    if args.redo_zeros:
        sink = out.with_suffix(".redo.csv")
        done: set[str] = set()
        if sink.exists():
            with open(sink, newline="") as f:
                done = {row["arxiv_id"] for row in csv.DictReader(f)}
        todo = [(i, int(y)) for i, (y, c) in sorted(existing.items()) if c == "0" and i not in done]
    else:
        done = set(existing)
        todo = [(i, y) for i, y in collect_ids(Path(args.file), cats, args.min_year, args.max_year) if i not in done]
    logger.info("Resuming with %d IDs already fetched", len(done))
    logger.info("%d IDs to fetch in %d batches", len(todo), (len(todo) + BATCH - 1) // BATCH)

    api_key = os.getenv("S2_API_KEY")
    headers = {"x-api-key": api_key} if api_key else {}
    if args.source == "openalex":
        headers = {"User-Agent": "arxiv-corpus-sampler (mailto:ops@example.invalid)"}  # polite pool, no identity
        # Keyless use shares a tiny daily budget per IP ($0.10, ~1000 requests); a free
        # key has its own $1/day. Read from the environment, never from the command line.
        if os.getenv("OPENALEX_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['OPENALEX_API_KEY']}"
        sleep = args.sleep or 0.2
        fetch = fetch_batch_openalex
    else:
        sleep = args.sleep or (1.1 if api_key else 3.1)  # 1 rps with key; 100/5min without (shared pool, often slower)
        fetch = fetch_batch

    write_header = not sink.exists()
    with httpx.Client(headers=headers, timeout=httpx.Timeout(30.0, connect=10.0)) as client, open(sink, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["arxiv_id", "year", "citation_count"])
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            counts = fetch(client, [i for i, _ in chunk])
            for i, y in chunk:
                w.writerow([i, y, counts.get(i, 0)])
            f.flush()
            logger.info("Fetched %d / %d", min(start + BATCH, len(todo)), len(todo))
            time.sleep(sleep)

    if args.redo_zeros:  # reached only when every zero row was re-fetched
        with open(sink, newline="") as f:
            redone = {row["arxiv_id"]: row["citation_count"] for row in csv.DictReader(f)}
        shutil.copyfile(out, out.with_suffix(".bak.csv"))
        tmp = out.with_suffix(".merged.csv")
        with open(tmp, "w", newline="") as f:
            mw = csv.writer(f)
            mw.writerow(["arxiv_id", "year", "citation_count"])
            for i, (y, c) in existing.items():
                mw.writerow([i, y, redone.get(i, c)])
        os.replace(tmp, out)
        logger.info("Merged %d re-fetched rows into %s (original kept as .bak.csv)", len(redone), out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    main()
