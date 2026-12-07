from __future__ import annotations

"""
Sync papers (authors, categories) from Postgres into Neo4j AuraDB.

Builds:
  (:Paper {arxiv_id, title})-[:AUTHORED_BY]->(:Author {name})
  (:Paper {arxiv_id, title})-[:HAS_CATEGORY]->(:Category {name})

Idempotent: uses MERGE so re-running after new papers are ingested does not
duplicate nodes or relationships. Safe to run repeatedly (e.g. after each
ingestion batch, or on a schedule).

Usage:
    DATABASE_URL=... NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... \
        python -m graph.graph_sync --limit 10000
"""
import argparse
import asyncio
import logging

logger = logging.getLogger(__name__)

_SYNC_CYPHER = """
MERGE (p:Paper {arxiv_id: $arxiv_id})
SET p.title = $title
WITH p
UNWIND $authors AS author_name
MERGE (a:Author {name: author_name})
MERGE (p)-[:AUTHORED_BY]->(a)
WITH p
UNWIND $categories AS category_name
MERGE (c:Category {name: category_name})
MERGE (p)-[:HAS_CATEGORY]->(c)
"""


# Without these, every MERGE scans all nodes of that label: the sync slowed from 700 to 300 papers/min
# by 25k papers (2026-12-04). A uniqueness constraint also creates the lookup index. Idempotent.
_CONSTRAINTS = (
    "CREATE CONSTRAINT paper_arxiv_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.arxiv_id IS UNIQUE",
    "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (a:Author) REQUIRE a.name IS UNIQUE",
    "CREATE CONSTRAINT category_name IF NOT EXISTS FOR (c:Category) REQUIRE c.name IS UNIQUE",
)


# Aura Free allows 200k nodes / 400k relationships. Stop a little short so a rerun's MERGEs never hit the
# hard limit, which would fail the nightly job instead of just skipping new papers.
NODE_CAP = 190_000
REL_CAP = 380_000


async def graph_counts(driver) -> tuple[int, int]:
    """(nodes, relationships) currently in the graph. Cheap (count store), and, being the first
    thing every nightly run does, it is also the keep-alive that stops Aura Free pausing an idle
    instance after ~3 days (and deleting it after ~30)."""
    async with driver.session() as session:
        nodes = await (await session.run("MATCH (n) RETURN count(n) AS c")).single()
        rels = await (await session.run("MATCH ()-[r]->() RETURN count(r) AS c")).single()
    return nodes["c"], rels["c"]


def select_within_caps(papers: list[dict], nodes: int, rels: int) -> list[dict]:
    """Longest prefix of `papers` that fits under the caps (upper bound: every author, category and the
    paper itself counted as new, so an already-synced paper is over- not under-counted)."""
    kept = []
    for paper in papers:
        n_links = len(paper.get("authors") or []) + len(paper.get("categories") or [])
        if nodes + 1 + n_links > NODE_CAP or rels + n_links > REL_CAP:
            break
        kept.append(paper)
        nodes, rels = nodes + 1 + n_links, rels + n_links
    return kept


async def sync_papers_to_graph(driver, papers: list[dict]) -> int:
    """
    Sync a list of paper dicts into Neo4j.

    Args:
        driver: A Neo4j AsyncDriver (from graph.neo4j_client.get_driver()).
        papers: List of dicts with keys: arxiv_id, title, authors, categories.

    Returns:
        Number of papers synced.
    """
    count = 0
    async with driver.session() as session:
        for stmt in _CONSTRAINTS:
            await session.run(stmt)
        for paper in papers:
            await session.run(
                _SYNC_CYPHER,
                {
                    "arxiv_id": paper["arxiv_id"],
                    "title": paper.get("title", ""),
                    "authors": paper.get("authors") or [],
                    "categories": paper.get("categories") or [],
                },
            )
            count += 1
    return count


# Aura Free caps at 200k nodes / 400k relationships (~7.3 rels per paper here), so the full corpus
# cannot fit. Take the top N per year by citations; uncited years (2025+) fall back to a stable hash order.
_PER_YEAR_SQL = (
    "SELECT arxiv_id, title, authors, categories FROM ("
    " SELECT arxiv_id, title, authors, categories, row_number() OVER ("
    "  PARTITION BY extract(year FROM published_at) ORDER BY citation_count DESC NULLS LAST, md5(arxiv_id)) AS rn"
    " FROM papers) t WHERE rn <= %s"
)


async def run_sync(limit: int = 50_000, since_hours: int | None = None, per_year: int | None = None) -> dict:
    """Fetch papers from Postgres and sync them into Neo4j.

    `since_hours` restricts to rows inserted recently (papers.created_at), which is
    what the nightly job passes so it only MERGEs the newcomers.
    """
    from db.connection import get_connection, init_pool
    from graph.neo4j_client import get_driver

    driver = get_driver()
    # First, before Postgres: this query is the keep-alive, so it must happen even if nothing
    # is new, the graph is full, or the database step below fails.
    nodes, rels = await graph_counts(driver)
    logger.info("Neo4j holds %d nodes / %d relationships (caps %d / %d)", nodes, rels, NODE_CAP, REL_CAP)
    if nodes >= NODE_CAP or rels >= REL_CAP:
        logger.warning("Graph is at its free-tier cap; skipping writes. New papers stay searchable in Postgres.")
        return {"synced": 0, "skipped": "cap", "nodes": nodes, "relationships": rels}

    await init_pool()

    async with get_connection() as conn:
        async with conn.cursor() as cur:
            if per_year:
                await cur.execute(_PER_YEAR_SQL, (per_year,))
            elif since_hours:
                await cur.execute(
                    "SELECT arxiv_id, title, authors, categories FROM papers "
                    "WHERE created_at >= NOW() - make_interval(hours => %s) LIMIT %s",
                    (since_hours, limit),
                )
            else:
                await cur.execute(
                    "SELECT arxiv_id, title, authors, categories FROM papers LIMIT %s",
                    (limit,),
                )
            col_names = [d[0] for d in cur.description]
            rows = await cur.fetchall()
            papers = [dict(zip(col_names, row)) for row in rows]

    fitting = select_within_caps(papers, nodes, rels)
    if len(fitting) < len(papers):
        logger.warning("Only %d of %d papers fit under the graph caps; the rest stay in Postgres only.", len(fitting), len(papers))
    count = await sync_papers_to_graph(driver, fitting)
    logger.info("Synced %d papers to Neo4j", count)
    return {"synced": count, "nodes": nodes, "relationships": rels}


def parse_args():
    p = argparse.ArgumentParser(description="Sync papers table into Neo4j graph")
    p.add_argument("--limit", type=int, default=50_000)
    p.add_argument("--since-hours", type=int, help="Only papers inserted in the last N hours (nightly job)")
    p.add_argument("--per-year", type=int, help="Top N papers per year by citations (fits the Aura Free caps); ignores --limit")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    asyncio.run(run_sync(limit=args.limit, since_hours=args.since_hours, per_year=args.per_year))
