from __future__ import annotations

"""
ArXiv metadata loader.

Reads the Kaggle arXiv metadata JSONL snapshot
(arxiv-metadata-oai-snapshot.json) and bulk-inserts into the papers table.

Download from: https://www.kaggle.com/datasets/Cornell-University/arxiv
(~4GB, 2.4M papers as of 2026)

Usage:
    python -m ingestion.loader \\
        --file /path/to/arxiv-metadata-oai-snapshot.json \\
        --limit 50000 \\
        --categories cs.LG,cs.AI,stat.ML \\
        --batch-size 500
"""
import argparse
import asyncio
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# New-style arXiv identifiers (0704.xxxxx onward) encode the v1 submission
# month in their YYMM prefix — a free, exact fallback when `versions` is absent.
_ARXIV_YYMM = re.compile(r"^(\d{2})(\d{2})\.")


def parse_published_at(rec: dict) -> Optional[datetime]:
    """True publication date: the timestamp arXiv received v1.

    NOT `update_date`. `update_date` is the day the OAI *metadata record* was last
    touched — a DOI added, a category cross-listed, a bulk re-index — which for
    27.7% of this corpus lands in a different year than the paper appeared, and for
    4,286 papers lands in 2019-2026, years in which this corpus (arXiv IDs 0704-1805,
    i.e. Apr 2007 - May 2018) published nothing at all. Every temporal analytic built
    on `update_date` therefore reports months that never happened.
    """
    versions = rec.get("versions") or []
    created = versions[0].get("created") if versions else None
    if created:
        try:
            # RFC 2822, e.g. "Mon, 2 Apr 2007 19:18:42 GMT"
            return parsedate_to_datetime(created)
        except (TypeError, ValueError):
            pass  # malformed v1 — fall through to the ID prefix
    match = _ARXIV_YYMM.match(rec.get("id", "") or "")
    if match:
        yy, mm = int(match.group(1)), int(match.group(2))
        if 1 <= mm <= 12:
            return datetime(2000 + yy, mm, 1, tzinfo=timezone.utc)
    return None


def parse_updated_at(rec: dict) -> Optional[datetime]:
    """Last metadata revision — this is what `update_date` actually means."""
    raw = rec.get("update_date")
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load ArXiv metadata into Postgres")
    parser.add_argument("--file", required=True, help="Path to arxiv-metadata-oai-snapshot.json")
    parser.add_argument("--limit", type=int, default=0, help="Max papers to load (default: no limit)")
    parser.add_argument("--categories", help="Comma-separated category filter, e.g. cs.LG,cs.AI")
    parser.add_argument("--batch-size", type=int, default=500, help="Insert batch size (default 500)")
    parser.add_argument("--db-url", help="Postgres URL (defaults to DATABASE_URL env var)")
    parser.add_argument("--min-year", type=int, help="Skip papers published before this year")
    parser.add_argument("--per-year", type=int, help="Keep at most N papers per year (see --rank-file / --hash-from-year)")
    parser.add_argument("--rank-file", help="citations.csv from ingestion.fetch_citations; years in it are ranked by citation_count")
    parser.add_argument("--hash-from-year", type=int, default=2025,
                        help="Years >= this are hash-sampled to --per-year instead of citation-ranked (default 2025)")
    parser.add_argument("--only-year", type=int, help="Load only this year (for promoting a hash year to citation-ranked later)")
    return parser.parse_args()


def parse_record(line: str) -> Optional[dict]:
    """Parse a single JSONL line into a paper dict. Returns None on error."""
    try:
        rec = json.loads(line.strip())
        # Parse authors
        if rec.get("authors_parsed"):
            authors = [" ".join(filter(None, parts)).strip() for parts in rec["authors_parsed"]]
        else:
            authors = [a.strip() for a in rec.get("authors", "").split(",") if a.strip()]
        # Parse categories
        categories = rec.get("categories", "").split()
        return {
            "arxiv_id": rec["id"],
            "title": rec.get("title", "").replace("\n", " ").strip(),
            "authors": authors,
            "categories": categories,
            "abstract": rec.get("abstract", "").strip(),
            "published_at": parse_published_at(rec),
            "updated_at": parse_updated_at(rec),
        }
    except Exception as e:
        logger.debug("Skipping malformed record: %s", e)
        return None


def iter_records(file_path: Path, filter_categories: set[str] | None):
    """Stream parsed, category-filtered records from the snapshot."""
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if filter_categories and not any(f'"{c}' in line or f" {c}" in line for c in filter_categories):
                continue  # cheap pre-filter before json.loads
            paper = parse_record(line)
            if paper is None:
                continue
            if filter_categories and not filter_categories.intersection(set(paper["categories"])):
                continue
            yield paper


def build_selector(args: argparse.Namespace, file_path: Path, filter_categories: set[str] | None):
    """Return keep(paper) -> bool implementing the per-year quota, or None when no quota is set."""
    if not args.per_year:
        return None
    from collections import Counter

    from ingestion.sampling import citation_keep, hash_keep, hash_threshold, load_citation_cutoffs

    counts: dict[str, int] = {}
    cutoffs: dict[int, tuple[int, int]] = {}
    if args.rank_file:
        counts, cutoffs = load_citation_cutoffs(Path(args.rank_file), args.per_year)
        print(f"Citation cutoffs per year: { {y: c for y, (c, _) in sorted(cutoffs.items())} }")

    # Hash years need the per-year population to size the threshold: one counting pass.
    per_year_pop: Counter = Counter()
    for paper in iter_records(file_path, filter_categories):
        dt = paper["published_at"]
        if dt and dt.year >= args.hash_from_year:
            per_year_pop[dt.year] += 1
    hash_thresholds = {y: hash_threshold(args.per_year, n) for y, n in per_year_pop.items()}
    print(f"Hash thresholds per year (of 10000): {dict(sorted(hash_thresholds.items()))}")

    def keep(paper: dict) -> bool:
        dt = paper["published_at"]
        if dt is None:
            return False
        year = dt.year
        if args.min_year and year < args.min_year:
            return False
        if args.only_year and year != args.only_year:
            return False
        if year >= args.hash_from_year:
            return hash_keep(paper["arxiv_id"], hash_thresholds.get(year, 0))
        if year not in cutoffs:
            return False  # citation year with no ranking data: nothing to rank by
        cutoff, tie = cutoffs[year]
        paper["citation_count"] = counts.get(paper["arxiv_id"], 0)
        return citation_keep(paper["arxiv_id"], paper["citation_count"], cutoff, tie)

    return keep


async def flush(get_connection, batch: list[dict]) -> int:
    """Insert a batch in one round trip; on failure fall back per row so one bad record can't sink it."""
    from db.queries import insert_paper, insert_papers_batch
    try:
        async with get_connection() as conn:
            await insert_papers_batch(conn, batch)
            await conn.commit()
        return len(batch)
    except Exception as e:
        logger.warning("Batch insert failed (%s); retrying row by row", e)
    n = 0
    async with get_connection() as conn:
        for p in batch:
            try:
                await insert_paper(conn, p)
                n += 1
            except Exception as e:
                logger.warning("Failed to insert paper %s: %s", p.get("arxiv_id"), e)
                await conn.rollback()
        await conn.commit()
    return n


async def main() -> None:
    args = parse_args()

    # Setup DB
    db_url = args.db_url or os.getenv("DATABASE_URL", "")
    if not db_url:
        print("ERROR: DATABASE_URL not set and --db-url not provided", file=sys.stderr)
        sys.exit(1)

    from db.connection import get_connection, init_pool
    await init_pool(database_url=db_url)

    filter_categories = set(args.categories.split(",")) if args.categories else None
    total = 0
    batch: list[dict] = []
    file_path = Path(args.file)

    print(f"Loading from {file_path}...")
    if filter_categories:
        print(f"Filtering to categories: {filter_categories}")
    print(f"Limit: {args.limit} papers, batch size: {args.batch_size}")

    keep = build_selector(args, file_path, filter_categories)
    for paper in iter_records(file_path, filter_categories):
        if args.limit and total >= args.limit:
            break
        if keep is not None and not keep(paper):
            continue

        batch.append(paper)

        if len(batch) >= args.batch_size:
            total += await flush(get_connection, batch)
            batch = []
            print(f"Loaded {total} papers...", flush=True)

    if batch:
        total += await flush(get_connection, batch)

    print(f"Done. Loaded {total} papers from {file_path.name}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
