from __future__ import annotations

"""
Wipe the paper corpus before a full reload (corpus v2, see docs/operations.md).

Dry-run by default: prints database size, row counts and the year distribution.
`--apply` drops the HNSW index (if any) and TRUNCATEs chunks and papers. TRUNCATE
reclaims space immediately with no MVCC copies, which is why this is safe on the
512 MB tier where a bulk DELETE or the rebalance.py CTAS backup is not.

Audit/LLM logs and LangGraph checkpoints are untouched.

Usage:
    PYTHONPATH=. python -m ingestion.reset_corpus            # dry-run
    PYTHONPATH=. python -m ingestion.reset_corpus --apply
"""
import argparse
import asyncio
import os
import sys

from ingestion.rebalance import _db_size, _row_counts


async def run(apply: bool) -> None:
    from db.connection import get_connection, init_pool

    await init_pool(database_url=os.environ["DATABASE_URL"])
    async with get_connection() as conn:
        size = await _db_size(conn)
        counts = await _row_counts(conn)
    print(f"Database size: {size / 1024 / 1024:.1f} MB")
    print(f"papers={counts['papers']:,} chunks={counts['chunks']:,}")
    print("by year:", dict(sorted(counts["by_year"].items())))
    if not apply:
        print("\nDry-run only. Re-run with --apply to DROP the HNSW index and TRUNCATE chunks, papers.")
        return

    async with get_connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
            await cur.execute("TRUNCATE TABLE chunks, papers RESTART IDENTITY")
        await conn.commit()
        size = await _db_size(conn)
    print(f"Truncated. Database size now {size / 1024 / 1024:.1f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description="Reset the paper corpus (dry-run by default)")
    p.add_argument("--apply", action="store_true", help="Actually truncate chunks and papers")
    args = p.parse_args()
    if not os.getenv("DATABASE_URL"):
        print("DATABASE_URL not set", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run(args.apply))


if __name__ == "__main__":
    main()
