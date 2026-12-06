from __future__ import annotations

"""
Agent tools: RAG retrieval, SQL analytics, web search.
Each tool is an async function that accepts a string input and returns a string result.
"""
import asyncio
import json
import logging
import os
import re
from typing import Callable

logger = logging.getLogger(__name__)


async def rag_retrieval_tool(query: str, categories: str | None = None) -> str:
    """
    Retrieve relevant paper chunks using hybrid search (dense vector + BM25 fused by RRF).

    Pipeline:
      1. Embed query with nomic-embed (search_query: prefix)
      2. Run hybrid RRF search: HNSW cosine + tsvector BM25 (falls back to pure vector if
         papers.search_tsv not present, i.e. migration 004 not yet applied)
      3. Return the top MAX_CONTEXT_CHUNKS (8) by RRF rank — no LLM rerank: it cost a
         serial call and ~1.1k tokens per question for an unproven ordering gain

    Args:
        query: The search query
        categories: Optional comma-separated ArXiv category filter (e.g. "cs.LG,cs.AI")

    Returns:
        JSON string with list of retrieved chunks and their metadata.
    """
    from agent.nodes import MAX_CONTEXT_CHUNKS
    from db.connection import get_connection
    from db.queries import search_similar_chunks_hybrid
    from ingestion.embed import embed_query

    category_list = [c.strip() for c in categories.split(",")] if categories else None

    try:
        query_embedding = embed_query(query)
        async with get_connection() as conn:
            results = await search_similar_chunks_hybrid(
                conn,
                query_embedding=query_embedding,
                query_text=query,
                k=MAX_CONTEXT_CHUNKS,
                categories=category_list,
                candidate_multiplier=6,  # 2 left the ViT paper out of the top 8 for its own question; 6 lifts it to 4th (2026-12-06)
            )

        return json.dumps({
            "tool": "rag_retrieval",
            "query": query,
            "results": results,
            "count": len(results),
        }, default=str)
    except Exception as e:
        logger.error("RAG retrieval failed: %s", e)
        return json.dumps({"tool": "rag_retrieval", "error": str(e), "results": []})


SQL_QUERY_TYPES = (
    "corpus_stats",
    "papers_by_category",
    "papers_by_year",
    "papers_by_month",
    "top_authors",
    "query_volume",
    "provider_latency",
    "experiments",
    "cost_by_node",
    "retry_overhead",
)

# Aliases for query types the planner keeps reaching for that don't exist. It is an
# LLM reading a prompt, not a schema, so it invents near-misses; mapping them beats
# returning "Unknown query_type" and letting the reporter conclude the corpus is empty.
_QUERY_TYPE_ALIASES = {
    "paper_count": "corpus_stats",
    "count_papers": "corpus_stats",
    "total_papers": "corpus_stats",
    "corpus_size": "corpus_stats",
    "stats": "corpus_stats",
    "categories": "papers_by_category",
    "category_counts": "papers_by_category",
    "papers_per_category": "papers_by_category",
    "papers_by_author": "top_authors",
    "authors": "top_authors",
    "publication_trend": "papers_by_month",
    "trends": "papers_by_month",
    "papers_per_month": "papers_by_month",
    "papers_per_year": "papers_by_year",
}


# Query types over the papers table, as opposed to the audit/eval log tables.
_CORPUS_QUERY_TYPES = {"papers_by_category", "papers_by_year", "papers_by_month", "top_authors"}


async def sql_analytics_tool(
    query_type: str,
    category: str | None = None,
    year: int | str | None = None,
    limit: int | str | None = None,
    **_ignored: object,
) -> str:
    """
    Run SQL analytics over the papers corpus and the operational logs.

    Every query type returns a *complete, pre-aggregated* answer plus a `summary`
    object carrying the totals. That is the whole design point. The previous version
    returned the 500 most-recent (category, month) rows out of 8001 and expected the
    reporter LLM to add them up; asked "how many papers are in the corpus?" the agent
    answered 3,098 against a true 50,000. Postgres counts; the LLM narrates.

    Args:
        query_type: One of SQL_QUERY_TYPES (near-miss names are aliased, not rejected).
        category: Optional ArXiv category filter, e.g. 'cs.LG'.
        year: Optional publication-year filter, e.g. 2015.
        limit: Optional row cap for the ranked lists (papers_by_category, top_authors).
        **_ignored: Swallows argument names the planner invented. The planner is an
            LLM, so it routinely emits plausible-but-undeclared kwargs (observed live:
            {"query_type": "papers_by_month", "category": "cs.LG", "agg": "sum"}).
            Without this, such a call raised TypeError, which the executor turned into
            {"error": ..., "results": []} — the tool reported as "called" while
            silently returning zero rows. Degrading to the valid subset of filters is
            far better than answering nothing.

    Returns:
        JSON string: {"tool", "query_type", "summary", "results", "count"}.
    """
    from db import queries
    from db.connection import get_connection

    if _ignored:
        logger.info("sql_analytics ignoring unsupported planner args: %s", sorted(_ignored))

    requested = (query_type or "").strip()
    query_type = _QUERY_TYPE_ALIASES.get(requested, requested)
    if query_type != requested:
        logger.info("sql_analytics mapped query_type %r -> %r", requested, query_type)

    # The planner emits numbers as ints or strings ("2023"); normalize, and drop
    # anything non-numeric rather than letting it reach the query layer.
    def _as_int(value: object, name: str) -> int | None:
        if value is None:
            return None
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            logger.info("sql_analytics ignoring non-numeric %s: %r", name, value)
            return None

    year = _as_int(year, "year")
    row_limit = _as_int(limit, "limit") or 25

    if query_type not in SQL_QUERY_TYPES:
        return json.dumps({
            "tool": "sql_analytics",
            "error": f"Unknown query_type: {requested}. Valid: {', '.join(SQL_QUERY_TYPES)}",
            "summary": {},
            "results": [],
            "count": 0,
        })

    try:
        summary: dict = {}
        async with get_connection() as conn:
            if query_type == "corpus_stats":
                stats = await queries.corpus_stats(conn)
                results, summary = [stats], stats
            elif query_type == "papers_by_category":
                results, summary = await queries.papers_by_category(conn, year=year, limit=row_limit)
            elif query_type == "papers_by_year":
                results, summary = await queries.papers_by_year(conn, category=category)
            elif query_type == "papers_by_month":
                results, summary = await queries.papers_by_month(conn, category=category, year=year)
            elif query_type == "top_authors":
                results, summary = await queries.top_authors(conn, category=category, limit=row_limit)
            elif query_type == "query_volume":
                results = await queries.rolling_query_volume(conn, days=7)
                summary = {"total_queries": sum(r.get("query_count", 0) for r in results)}
            elif query_type == "provider_latency":
                results = await queries.provider_p95_latency(conn)
            elif query_type == "experiments":
                results = await queries.get_experiments_summary(conn)
            elif query_type == "cost_by_node":
                results = await queries.llm_cost_by_node(conn)
            else:  # retry_overhead — the last member of SQL_QUERY_TYPES
                results = await queries.retry_overhead_summary(conn)

            if not results and query_type in _CORPUS_QUERY_TYPES:
                stats = await queries.corpus_stats(conn)
                coverage = f"{stats.get('earliest_publication')} to {stats.get('latest_publication')}"

        if not results:
            summary = dict(summary)
            if query_type in _CORPUS_QUERY_TYPES:
                # Usually a year outside the corpus ("cs.LG in 2023"). Saying so lets
                # the reporter answer the question; the old log-table note below
                # claimed the opposite, and the empty result was then dropped for
                # unrelated RAG chunks.
                summary["corpus_coverage"] = coverage
                summary["note"] = (
                    f"No papers match these filters. The corpus only covers {coverage}, "
                    "so filters outside that range return nothing."
                )
            else:
                summary["note"] = (
                    f"No rows for {query_type}. This means the underlying table is empty "
                    "for this window, not that the corpus lacks the data."
                )

        return json.dumps({
            "tool": "sql_analytics",
            "query_type": query_type,
            "summary": summary,
            "results": results,
            "count": len(results),
        }, default=str)
    except Exception as e:
        logger.error("SQL analytics failed: %s", e)
        return json.dumps({
            "tool": "sql_analytics", "error": str(e), "summary": {}, "results": [], "count": 0,
        })


async def arxiv_search_tool(query: str, max_results: int = 8) -> str:
    """
    Search all of arXiv live (title/abstract keyword search via the arXiv API).

    The embedded corpus is a sample, so a paper a user names may not be in it. This
    tool fetches metadata for any arXiv paper at question time, zero storage. Results
    route into `aux_results` like web_search. Keyword search only, not semantic.
    """
    from ingestion.arxiv_api import query as arxiv_query

    max_results = max(1, min(int(max_results or 8), 20))  # aux block renders at most 25 rows
    words = [w for w in re.sub(r"[^\w\s.-]", " ", query).split() if w]
    if not words:
        return json.dumps({"tool": "arxiv_search", "query": query, "error": "empty query", "results": [], "count": 0})
    # arXiv IDs go straight to id lookup; otherwise AND the words over all fields.
    if len(words) == 1 and re.fullmatch(r"\d{4}\.\d{4,5}", words[0]):
        search = f"id:{words[0]}"
    else:
        search = " AND ".join(f"all:{w}" for w in words[:12])
    try:
        papers = await asyncio.to_thread(arxiv_query, search, max_results)
    except Exception as e:
        logger.error("arXiv search failed: %s", e)
        return json.dumps({"tool": "arxiv_search", "query": query, "error": str(e), "results": [], "count": 0})
    results = [
        {
            "arxiv_id": p["arxiv_id"],
            "title": p["title"],
            "authors": p["authors"][:6],
            "published": p["published_at"].date().isoformat() if p.get("published_at") else None,
            "categories": p["categories"][:4],
            "abstract": p["abstract"][:600],
        }
        for p in papers
    ]
    if not results:
        return json.dumps({"tool": "arxiv_search", "query": query, "error": "arXiv returned no results", "results": [], "count": 0})
    return json.dumps({
        "tool": "arxiv_search",
        "query": query,
        "summary": {"note": "Live arXiv API results (keyword match over all of arXiv, not the embedded corpus)."},
        "results": results,
        "count": len(results),
    }, default=str)


async def web_search_tool(query: str) -> str:
    """
    Search the web using DuckDuckGo for out-of-corpus or recent information.

    Args:
        query: Search query string

    Returns:
        JSON string with search results (title, url, snippet).
    """
    try:
        # `ddgs` is the maintained package; the old `duckduckgo_search` name still
        # imports but its backend returns an empty list for every query instead of
        # raising, so the tool reported success with zero results and the reporter
        # answered from nothing.
        from ddgs import DDGS

        def _sync_search() -> list:
            with DDGS() as ddgs:
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    }
                    for r in ddgs.text(query, max_results=5)
                ]

        results = await asyncio.to_thread(_sync_search)
        if not results:
            # Surface the miss instead of returning a well-formed empty payload:
            # an empty result set is indistinguishable from a broken backend to the
            # reporter, which is exactly how the stale-package outage stayed silent.
            return json.dumps({
                "tool": "web_search",
                "query": query,
                "error": "web search returned no results",
                "results": [],
                "count": 0,
            })
        return json.dumps({
            "tool": "web_search",
            "query": query,
            "results": results,
            "count": len(results),
        })
    except Exception as e:
        logger.error("Web search failed: %s", e)
        return json.dumps({"tool": "web_search", "error": str(e), "results": []})


# Fixed, parameterized Cypher templates — deliberately not LLM-generated, so a
# malformed or unbounded query can never reach the graph database.
# The author templates match on *tokens*, not on `{name: $value}`. An exact match
# looked correct but never fired in practice: the graph stores names surname-first
# with affiliations ("Bengio Yoshua Universite de Montreal"), while the planner emits
# natural order ("Yoshua Bengio"), so every author query returned zero rows and
# silently fell through to the Postgres fallback — the graph was never the backend
# that answered. Requiring every token to appear makes the lookup order-insensitive
# and affiliation-tolerant, matching `db.queries.author_tokens` semantics exactly so
# both backends return the same rows.
_GRAPH_CYPHER_TEMPLATES = {
    "papers_by_author": (
        "MATCH (a:Author) WHERE all(t IN $tokens WHERE toLower(a.name) CONTAINS t) "
        "MATCH (p:Paper)-[:AUTHORED_BY]->(a) "
        "RETURN DISTINCT p.arxiv_id AS arxiv_id, p.title AS title LIMIT 20"
    ),
    "papers_by_category": (
        "MATCH (p:Paper)-[:HAS_CATEGORY]->(c:Category {name: $value}) "
        "RETURN p.arxiv_id AS arxiv_id, p.title AS title LIMIT 20"
    ),
    "coauthors": (
        # Same shape and order as db.queries.coauthors (coauthor, shared_papers,
        # most frequent first). It used to return DISTINCT bare names in arbitrary
        # order, so "most frequent co-authors" was unanswerable whenever Neo4j —
        # rather than the Postgres fallback — was the backend that replied.
        "MATCH (a:Author) WHERE all(t IN $tokens WHERE toLower(a.name) CONTAINS t) "
        "MATCH (a)<-[:AUTHORED_BY]-(p:Paper)-[:AUTHORED_BY]->(co:Author) "
        "WHERE NOT all(t IN $tokens WHERE toLower(co.name) CONTAINS t) "
        "RETURN co.name AS coauthor, count(DISTINCT p) AS shared_papers "
        "ORDER BY shared_papers DESC, coauthor LIMIT 20"
    ),
}


async def _graph_query_neo4j(query_type: str, value: str) -> list[dict]:
    """Run one fixed Cypher template. Raises if the graph is unreachable."""
    from db.queries import author_tokens
    from graph.neo4j_client import get_driver

    # Lowercased to pair with the templates' toLower(a.name).
    tokens = [t.lower() for t in author_tokens(value)]
    if query_type != "papers_by_category" and not tokens:
        # No usable tokens: `CONTAINS ''` would match every author in the graph.
        return []

    driver = get_driver()
    async with driver.session() as session:
        result = await session.run(
            _GRAPH_CYPHER_TEMPLATES[query_type], {"value": value, "tokens": tokens}
        )
        return await result.data()


async def _graph_query_postgres(query_type: str, value: str) -> tuple[list[dict], dict]:
    """Answer the same relational question from the `papers` TEXT[] columns."""
    from db.connection import get_connection
    from db.queries import coauthors, papers_by_author, papers_in_category

    handler = {
        "papers_by_author": papers_by_author,
        "papers_by_category": papers_in_category,
        "coauthors": coauthors,
    }[query_type]

    async with get_connection() as conn:
        return await handler(conn, value)


async def graph_query_tool(query_type: str, value: str) -> str:
    """
    Answer relational questions (co-authorship, shared subfields) about the corpus.

    Tries the Neo4j knowledge graph first and falls back to the equivalent
    Postgres query when the graph is unreachable *or* returns nothing.

    Falling back on an empty result, not just on an exception, is deliberate.
    The Cypher templates match author nodes on `{name: $value}` exactly, but
    ArXiv stores names surname-first with affiliations attached ("Bengio Yoshua
    Universite de Montreal"), so a natural-order name from the planner returns
    zero records rather than an error. Treating empty-from-graph as "ask
    Postgres" turns that silent miss into an answer.

    Args:
        query_type: One of: 'papers_by_author', 'papers_by_category', 'coauthors'
        value: The author name or category code to query for.

    Returns:
        JSON string with list of results and their metadata.
    """
    if query_type not in _GRAPH_CYPHER_TEMPLATES:
        return json.dumps({
            "tool": "graph_query",
            "error": f"Unknown query_type: {query_type}. Valid: {list(_GRAPH_CYPHER_TEMPLATES)}",
            "results": [],
        })

    if os.getenv("NEO4J_URI"):
        try:
            records = await _graph_query_neo4j(query_type, value)
            if records:
                return json.dumps({
                    "tool": "graph_query",
                    "query_type": query_type,
                    "value": value,
                    "results": records,
                    "count": len(records),
                    "summary": {"source": "neo4j"},
                }, default=str)
            logger.info("Neo4j returned no rows for %s=%r; falling back to Postgres",
                        query_type, value)
        except Exception as e:
            logger.warning("Neo4j unavailable (%s); falling back to Postgres", e)

    try:
        rows, summary = await _graph_query_postgres(query_type, value)
        return json.dumps({
            "tool": "graph_query",
            "query_type": query_type,
            "value": value,
            "summary": summary,
            "results": rows,
            "count": len(rows),
        }, default=str)
    except Exception as e:
        logger.error("Graph query failed: %s", e)
        return json.dumps({"tool": "graph_query", "error": str(e), "results": []})


# OpenAI-format tool definitions for the LangGraph Planner
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "rag_retrieval",
            "description": "Search the ArXiv ML paper corpus using semantic similarity. Use for questions about paper content, methods, findings, or authors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Semantic search query"},
                    "categories": {"type": "string", "description": "Optional comma-separated ArXiv categories to filter (e.g. 'cs.LG,cs.AI')"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_analytics",
            "description": "Run SQL analytics over the papers database. Use for counting papers, corpus size, category and author rankings, publication trends, and operational metrics. Returns pre-aggregated totals — read the summary rather than adding up rows.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_type": {
                        "type": "string",
                        "enum": list(SQL_QUERY_TYPES),
                        "description": (
                            "corpus_stats: total papers/chunks/authors/categories and the corpus date range — use for 'how many papers', 'how big is the corpus'. "
                            "papers_by_category: paper counts per ArXiv category, largest first. "
                            "papers_by_year: publication counts per year (optionally one category). "
                            "papers_by_month: monthly publication counts (optionally one category and/or year). "
                            "top_authors: most prolific authors (optionally within one category). "
                            "query_volume: recent daily user-query volume. provider_latency: LLM latency stats. "
                            "experiments: RAGAS eval metrics. cost_by_node: $ cost and latency per agent node per day. "
                            "retry_overhead: cost/latency attributable to Critic-triggered retries vs the happy path."
                        ),
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional ArXiv category filter (e.g. 'cs.LG', 'cs.AI') for papers_by_year, papers_by_month and top_authors. Omit for corpus-wide numbers.",
                    },
                    "year": {
                        "type": "integer",
                        "description": "Optional publication-year filter (e.g. 2015) for papers_by_category and papers_by_month.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Optional row cap for the ranked lists papers_by_category and top_authors (default 25).",
                    },
                },
                "required": ["query_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Look up papers on all of arXiv by title words, keywords or arXiv ID via the live arXiv API. Use when the user names a specific paper, asks about a paper that rag_retrieval did not find, or wants the newest papers on a topic. Keyword match, not semantic.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Title words, keywords, or an arXiv ID like 2106.09685"},
                    "max_results": {"type": "integer", "description": "Number of papers to return (default 8, max 20)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for recent or out-of-corpus information. Use when the question is about current events, recent papers not in the corpus, or general knowledge.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Web search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "graph_query",
            "description": "Query the paper knowledge graph for relational questions: what else an author has written, co-authorship, or papers sharing a subfield/category. Use for questions like 'what else has this author published' or 'who are this author's collaborators', not for content/topic search (use rag_retrieval for that).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query_type": {
                        "type": "string",
                        "enum": ["papers_by_author", "papers_by_category", "coauthors"],
                        "description": "papers_by_author: papers written by a given author. papers_by_category: papers in a given ArXiv category. coauthors: other authors who have co-written a paper with the given author.",
                    },
                    "value": {
                        "type": "string",
                        "description": "The author name (for papers_by_author/coauthors) or category code like 'cs.LG' (for papers_by_category)",
                    },
                },
                "required": ["query_type", "value"],
            },
        },
    },
]

# Dispatch map: tool name → async function
TOOL_DISPATCH: dict[str, Callable] = {
    "rag_retrieval": rag_retrieval_tool,
    "sql_analytics": sql_analytics_tool,
    "web_search": web_search_tool,
    "arxiv_search": arxiv_search_tool,
    "graph_query": graph_query_tool,
}
