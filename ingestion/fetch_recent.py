from __future__ import annotations

"""
Nightly ingestion: pull yesterday's cs.LG/AI/CL/CV submissions from the arXiv API,
keep the hash sample, upsert into `papers`, then evict beyond the paper budget.

Runs from .github/workflows/scheduled.yml. Embedding (ingestion.pipeline) and the
Neo4j sync (graph.graph_sync --since-hours) run as separate steps after this.

Steps:
  1. Query arXiv for submissions in [now - hours, now], paging 500 at a time with
     a 3 s pause (arXiv's published limit).
  2. Keep a paper iff md5(arxiv_id) mod 10000 < --hash-threshold — the same rule
     the bulk loader applied to 2025+, so new papers join at the same density.
  3. insert_paper (idempotent upsert) for each kept paper.
  4. --budget N: delete papers beyond N, oldest year first, lowest citation
     count first, then by hash bucket descending; VACUUM afterwards.
  5. Fail (exit 1) if pg_database_size exceeds --max-mb, so the workflow alerts.

Usage:
    PYTHONPATH=. python -m ingestion.fetch_recent --hours 30 --hash-threshold 1050 --budget 100000
"""
import argparse
import asyncio
import logging
import os
import sys
import time
from datetime import datetime, timedelta, timezone

from ingestion.arxiv_api import query, submitted_window
from ingestion.sampling import hash_keep

logger = logging.getLogger(__name__)

CATEGORIES = ["cs.LG", "cs.AI", "cs.CL", "cs.CV"]
PAGE = 500

# One eviction pass: papers beyond the budget, worst first. ON DELETE CASCADE
# removes their chunks. Years with citations evict the least-cited; hash years
# (citation_count NULL) evict by a hash order so the sample stays uniform.
# shortcut: this SQL hash (first 32 bits of md5) differs from sampling.hash_bucket (full md5 mod 10000);
# both are uniform so eviction stays unbiased, upgrade to a stored bucket column if the two must agree.
_EVICT_SQL = """
    DELETE FROM papers WHERE id IN (
        SELECT id FROM papers
        ORDER BY EXTRACT(YEAR FROM published_at) ASC NULLS FIRST,
                 citation_count ASC NULLS LAST,
                 ('x' || substr(md5(arxiv_id), 1, 8))::bit(32)::int DESC
        LIMIT %s
    )
"""


def fetch_window(hours: int) -> list[dict]:
    until = datetime.now(timezone.utc)
    since = until - timedelta(hours=hours)
    search = submitted_window(CATEGORIES, since, until)
    papers: list[dict] = []
    start = 0
    while True:
        page = query(search, max_results=PAGE, start=start, retries=3)
        papers.extend(page)
        if len(page) < PAGE:
            break
        start += PAGE
        time.sleep(3)
    return papers


CHECKPOINT_DAYS = 7
LOG_DAYS = 90
# A LangGraph thread is deleted whole once its newest checkpoint is older than the
# window, so a live conversation is never cut in half. Blob/write rows carry no
# timestamp; they go with their thread.
_PRUNE_SQL = (
    ("checkpoint_writes", "DELETE FROM checkpoint_writes WHERE thread_id IN (SELECT thread_id FROM stale_threads)"),
    ("checkpoint_blobs", "DELETE FROM checkpoint_blobs WHERE thread_id IN (SELECT thread_id FROM stale_threads)"),
    ("checkpoints", "DELETE FROM checkpoints WHERE thread_id IN (SELECT thread_id FROM stale_threads)"),
)
_STALE = ("CREATE TEMP TABLE stale_threads ON COMMIT DROP AS SELECT thread_id FROM checkpoints "
          "GROUP BY thread_id HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %s)")


async def prune_ops_tables(get_connection) -> None:
    """Keep the unbounded tables bounded (docs: Storage plan). Missing tables are skipped."""
    async with get_connection() as conn:
        async with conn.cursor() as cur:
            try:
                await cur.execute(_STALE, (CHECKPOINT_DAYS,))
                for name, sql in _PRUNE_SQL:
                    await cur.execute(sql)
                    logger.info("pruned %d rows from %s", cur.rowcount, name)
            except Exception as e:  # no checkpointer tables yet (e.g. in-memory deployments)
                logger.warning("checkpoint prune skipped: %s", e)
                await conn.rollback()
            for table in ("llm_call_log", "query_audit_log"):
                await cur.execute(f"DELETE FROM {table} WHERE ts < now() - make_interval(days => %s)", (LOG_DAYS,))
                logger.info("pruned %d rows from %s", cur.rowcount, table)
        await conn.commit()


async def run(hours: int, threshold: int, budget: int | None, max_mb: float) -> None:
    from db.connection import get_connection, init_pool
    from db.queries import insert_paper

    papers = fetch_window(hours)
    kept = [p for p in papers if hash_keep(p["arxiv_id"], threshold)]
    logger.info("arXiv returned %d papers in the last %dh; hash rule keeps %d", len(papers), hours, len(kept))

    await init_pool(database_url=os.environ["DATABASE_URL"])
    inserted = 0
    async with get_connection() as conn:
        for p in kept:
            try:
                await insert_paper(conn, p)
                inserted += 1
            except Exception as e:  # one bad record must not sink the night
                logger.warning("insert failed for %s: %s", p["arxiv_id"], e)
        await conn.commit()
    logger.info("Upserted %d papers", inserted)

    evicted = 0
    if budget:
        async with get_connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT count(*) FROM papers")
                total = (await cur.fetchone())[0]
                over = max(0, total - budget)
                if over:
                    await cur.execute(_EVICT_SQL, (over,))
                    evicted = cur.rowcount
            await conn.commit()
        if evicted:
            async with get_connection() as conn:
                await conn.set_autocommit(True)  # VACUUM cannot run inside a transaction
                async with conn.cursor() as cur:
                    await cur.execute("VACUUM ANALYZE chunks")
                    await cur.execute("VACUUM ANALYZE papers")
        logger.info("Evicted %d papers beyond budget %d", evicted, budget)

    await prune_ops_tables(get_connection)

    async with get_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("SELECT pg_database_size(current_database()), (SELECT count(*) FROM papers)")
            size, total = await cur.fetchone()
            await cur.execute(
                "SELECT relname, pg_total_relation_size(oid)/1048576.0 FROM pg_class "
                "WHERE relnamespace = 'public'::regnamespace AND relkind = 'r' ORDER BY 2 DESC LIMIT 3")
            top = ", ".join(f"{n}={m:.1f}" for n, m in await cur.fetchall())
    mb = size / 1024 / 1024
    print(f"largest tables (MB): {top}")
    print(f"papers={total:,} fetched={len(papers)} kept={len(kept)} evicted={evicted} db={mb:.1f} MB")
    if mb > max_mb:
        print(f"::error::database is {mb:.1f} MB, over the {max_mb:.0f} MB ceiling", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    p = argparse.ArgumentParser(description="Nightly arXiv ingestion")
    p.add_argument("--hours", type=int, default=30, help="Look-back window (default 30: a day plus overlap)")
    p.add_argument("--hash-threshold", type=int, default=int(os.getenv("CORPUS_HASH_THRESHOLD", "1050")),
                   help="Keep paper iff md5(arxiv_id) mod 10000 < this; the loader prints the value it used")
    p.add_argument("--budget", type=int, default=int(os.getenv("CORPUS_PAPER_BUDGET", "0")) or None,
                   help="Evict papers beyond this count (default: no eviction)")
    p.add_argument("--max-mb", type=float, default=400, help="Fail if the database exceeds this (default 400)")
    args = p.parse_args()
    if not os.getenv("DATABASE_URL"):
        print("DATABASE_URL not set", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run(args.hours, args.hash_threshold, args.budget, args.max_mb))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
