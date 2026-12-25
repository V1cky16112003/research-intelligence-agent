from __future__ import annotations

"""
LangGraph node implementations: Planner, Executor, Reporter, Critic.

Flow: START → planner → executor → reporter(draft) → critic → ┬─ RETRY → executor
                                                               └─ PASS  → END
"""
import inspect
import json
import logging
import os
import re

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
# Groq's free tier caps qwen3.8-27b at 1000 output tokens per minute and rejects a larger
# single request outright ("Request too large ... OTPM: Limit 1000, Requested 1024").
REPORTER_MAX_TOKENS = 900
TRUNCATED_NOTE = "\n\n_This answer was cut off at the length limit. Ask a narrower question to get the rest._"
MAX_CONTEXT_CHUNKS = 8  # what the reporter and critic actually see; also the retrieval k

# System prompts — keep them tight
PLANNER_SYSTEM = """You plan tool calls for a research assistant over an ArXiv ML paper corpus.

Tools:
- rag_retrieval {query}: semantic search over paper content, methods, findings.
- sql_analytics {query_type, category?, year?, limit?}: corpus analytics; results carry a pre-computed "summary" with the totals. query_type:
  corpus_stats (total papers/chunks/authors/categories, date range; no filters), papers_by_category, papers_by_year, papers_by_month, top_authors (most prolific), query_volume (user questions asked), provider_latency (LLM p95 latency), experiments (RAGAS metrics), cost_by_node ($/latency per agent node), retry_overhead (cost of critic retries).
- arxiv_search {query}: live arXiv lookup by title words, keywords or arXiv ID. The corpus is a sample, so use it when the user names a specific paper or wants the newest papers.
- web_search {query}: recent or out-of-corpus information.
- graph_query {query_type, value}: relational questions. query_type: papers_by_author (what else has X published; value=author name), coauthors (X's collaborators; value=author name), papers_by_category (value=category code like "cs.LG"; not for topic descriptions, use rag_retrieval).

Respond with a JSON array: [{"step": "description", "tool": "tool_name", "args": {"arg": "value"}}]
Use only the argument names listed. 1-2 steps for simple queries, at most 3. Emit only steps that fetch data (a later stage writes the answer): no "synthesize" step, and never a rag_retrieval step with empty args.

If the query is a follow-up to the previous question shown (pronoun like "that"/"it", or asks to elaborate, clarify, rephrase or summarize the prior answer) and needs no new information, respond with []. Do not search for words in the follow-up itself; the earlier context is reused automatically."""

CRITIC_SYSTEM = """You are a research quality critic. Review the draft answer against the retrieved context.
Rate the answer and decide: PASS or RETRY.
- PASS: the draft is grounded in the context and addresses the question. If the context contains
  SQL Analytics Results, an answer built from those numbers is fully grounded and should PASS even
  though it cites no paper titles — SQL analytics questions (counts, trends, stats) have no papers
  to cite by nature, so "no paper citations" is NOT a reason to RETRY when SQL results are present.
  A figure taken from the SQL Analytics Summary is correct by definition: those totals are computed
  in the database, so PASS a draft that quotes them even if the individual rows shown do not
  visibly add up to it. Never RETRY because you could not re-derive a number by hand.
- RETRY: the draft is vague, contains claims unsupported by the context, or misses the key question.
  If the context is marked as truncated, absent evidence is not contradicting evidence — do not
  RETRY on that basis alone.

Respond with JSON only (no markdown fences):
{"verdict": "PASS" or "RETRY", "reason": "brief reason", "refined_query": "improved search query if RETRY, else null"}

If RETRY, set refined_query to a more specific search query that would retrieve better evidence."""

REPORTER_SYSTEM = """You are a research report writer. Answer the question using ONLY the information in the provided context.
- Do NOT add facts, claims, or details from your training knowledge that are not explicitly present in the context
- If the context does not contain enough information to answer, say so explicitly rather than filling gaps from memory
- Be specific and factual, citing papers by title and arxiv_id when available
- If SQL results are present, include relevant statistics
- If the SQL Analytics Summary has a "note" (e.g. the corpus date range when nothing matched), state it — it explains the result
- The corpus is a sample of arXiv (the most-cited CS papers per year, plus a uniform sample of recent years), not all of arXiv: phrase counts and trends as "in this corpus", and a paper being absent means it was not sampled, not that it does not exist
- Keep the answer focused and under 400 words
- End with a brief "Sources" list if there are citations"""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """Extract the first JSON object or array from text.

    Handles markdown code fences (```json ... ```) and bare JSON.
    Falls back to the stripped text if no delimited block is found.
    """
    # Try balanced brace/bracket extraction first
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        return match.group(1)
    return text.strip()


def _filter_tool_args(tool_fn, args: dict) -> dict:
    """Drop planner-invented kwargs the tool does not declare.

    The planner is an LLM, so it emits plausible-but-undeclared argument names
    (observed live: sql_analytics with "year" and "agg"). Calling the tool with those
    raised TypeError, which the executor converted into an empty result — the tool
    reported as "called" while returning nothing, which reads downstream as "the
    corpus has no data" rather than "the call was malformed". Tools that declare
    **kwargs opt out and receive everything.
    """
    if not isinstance(args, dict):
        return {}
    try:
        params = inspect.signature(tool_fn).parameters
    except (TypeError, ValueError):
        return args
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return args
    accepted = {k: v for k, v in args.items() if k in params}
    dropped = set(args) - set(accepted)
    if dropped:
        logger.info("Dropping unsupported args %s for %s", sorted(dropped), getattr(tool_fn, "__name__", tool_fn))
    return accepted


# The critic reviews a bounded slice of the context to keep its prompt small. The
# bound used to be a blind context[:1200], which on any SQL query returning more
# than a handful of rows cut off mid-array — so the critic compared the draft's
# totals against a fragment of the evidence, "found" a mismatch every single pass,
# and burned all MAX_RETRIES cycles on a draft that was correct. Two things fix it:
# keep the authoritative summary whole, and label the cut so absent evidence is not
# mistaken for unsupported claims.
CRITIC_CONTEXT_CHARS = 4000
# How much of the draft the critic sees. The reporter writes up to ~400 words (~2.5k
# chars), so this cuts most drafts mid-sentence; see docs/critic_eval.md.
CRITIC_DRAFT_CHARS = 800
# "deterministic" (default): rule-based grounding check, no LLM call. "llm": the gpt-oss Critic.
# Default chosen from docs/critic_eval.md: the LLM Critic had 29% false retries and negative uplift.
CRITIC_MODE = os.getenv("CRITIC_MODE", "deterministic")

# Rows shown per aux tool (graph_query, web_search). The graph tool already caps
# its own result sets, but web_search is an external feed with no such guarantee,
# so the context builder bounds it independently rather than trusting the source.
MAX_AUX_ROWS = 25


def _critic_context(context: str, sql_summary: dict | None = None) -> str:
    """Bound the critic's view of the context without cutting away the numbers."""
    if len(context) <= CRITIC_CONTEXT_CHARS:
        return context
    notice = "\n\n[Context truncated for review. Anything above is complete and authoritative; do not treat material missing here as unsupported.]"
    if sql_summary:
        head = (
            "SQL Analytics Summary (authoritative totals, complete):\n"
            + json.dumps(sql_summary, default=str, indent=2)
        )
        separator = "\n\n"
        budget = max(0, CRITIC_CONTEXT_CHARS - len(head) - len(separator) - len(notice))
        return f"{head}{separator}{context[:budget]}{notice}"
    return context[:CRITIC_CONTEXT_CHARS] + notice


def _call_record(resp: dict) -> dict:
    """Extract the cost/latency fields the gateway attached to a chat() response
    into a flat record for the llm_calls accumulator (see state.py)."""
    return {
        "node": resp.get("node", "unknown"),
        "provider": resp.get("provider"),
        "model": resp.get("model"),
        "tokens_in": resp.get("tokens_in", 0),
        "tokens_out": resp.get("tokens_out", 0),
        "cost_usd": resp.get("cost_usd", 0.0),
        "latency_ms": resp.get("latency_ms", 0),
        "is_retry": resp.get("is_retry", False),
        "cached": resp.get("cached", False),
    }


def _build_context(
    chunks: list,
    sql: list,
    sql_summary: dict | None = None,
    aux_results: list | None = None,
) -> str:
    """Build a formatted context string from every tool's output."""
    parts = []
    for i, chunk in enumerate(chunks[:MAX_CONTEXT_CHUNKS]):
        title = chunk.get("title", "Unknown")
        arxiv_id = chunk.get("arxiv_id", "")
        content = chunk.get("content", "")[:600]
        parts.append(f"[{i+1}] {title} ({arxiv_id})\n{content}")
    if sql_summary:
        # First, and separately, because it is the answer. Every sql_analytics query
        # type computes its totals in Postgres precisely so the reporter never has to
        # sum a list — the old context put only raw rows here, and the reporter's
        # hand-summing produced 3,098 for a corpus of 50,000.
        parts.append(
            "\nSQL Analytics Summary (authoritative totals — use these numbers directly, "
            f"do not recompute them from the rows below):\n{json.dumps(sql_summary, default=str, indent=2)}"
        )
    if sql:
        # No truncation here — the SQL tool itself already bounds every result set
        # (db.queries.MAX_ANALYTICS_ROWS) and states in its summary when a bound bit.
        parts.append(f"\nSQL Analytics Results:\n{json.dumps(sql, default=str, indent=2)}")
    for entry in aux_results or []:
        # graph_query / web_search. Same shape as the SQL block: summary first
        # (it carries totals and, for author lookups, the stored name variants
        # that were actually matched), then the rows.
        label = {
            "graph_query": "Knowledge Graph Results",
            "web_search": "Web Search Results",
            "arxiv_search": "arXiv API Results (live, outside the embedded corpus)",
        }.get(entry.get("tool", ""), f"{entry.get('tool', 'Tool')} Results")
        rows = entry.get("results") or []
        if not rows:
            continue
        block = [f"\n{label}:"]
        if entry.get("summary"):
            block.append(json.dumps(entry["summary"], default=str, indent=2))
        block.append(json.dumps(rows[:MAX_AUX_ROWS], default=str, indent=2))
        parts.append("\n".join(block))
    return "\n\n".join(parts) if parts else "No relevant context found in corpus."


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

# Queries that can only be a plain semantic search skip the planner LLM call (~1.1k
# input tokens, one serial round trip). Anything hinting at SQL analytics, the graph,
# a named paper, fresh/web info or a multi-part question still goes to the LLM.
# shortcut: keyword heuristic, errs toward the LLM; tune from llm_call_log if too many/few.
_NEEDS_PLANNER = re.compile(
    r"\b(?:how\s+(?:many|much|fast|slow)|count|total|number\s+of|statistics?|stats|per\s+(?:year|month|category)"
    r"|trends?|corpus|dataset|top\s+\d*\s*authors?|most\s+(?:prolific|papers|cited)|authors?|co-?authors?|collaborat\w*"
    r"|who\s+(?:has|wrote|published|worked)|published\s+by|written\s+by|else\s+has|categor(?:y|ies)|cs\.[a-z]{2}"
    r"|latency|cost|retr(?:y|ies)|query\s+volume|ragas|faithfulness|arxiv|titled?|latest|newest|recent|today"
    r"|this\s+(?:week|month|year)|news|web|google|online|compare|versus|vs)\b"
    r"|\"[^\"]+\"|\d{4}\.\d{4,5}",
    re.IGNORECASE,
)


def _is_plain_search(state: dict) -> bool:
    # A follow-up may need the empty plan, which only the LLM can recognise.
    if state.get("previous_user_query"):
        return False
    return not _NEEDS_PLANNER.search(state.get("user_query", ""))


async def planner_node(state: dict) -> dict:
    """Decompose user query into a tool-execution plan."""
    if _is_plain_search(state):
        logger.info("Planner skipped — plain semantic search")
        return {
            "plan": [{"step": "search papers", "tool": "rag_retrieval", "args": {"query": state["user_query"]}}],
            "current_step": 0,
            "llm_calls": [],
        }

    from agent.registry import get_gateway
    gw = get_gateway()

    previous_user_query = state.get("previous_user_query")
    user_content = f"Query: {state['user_query']}"
    if previous_user_query:
        user_content = f"Previous question in this conversation: {previous_user_query}\n\n{user_content}"

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": user_content},
    ]

    resp = await gw.chat(messages, temperature=0.1, max_tokens=512, node="planner")
    provider = resp["provider"]
    content = resp.get("content") or "[]"

    # Parse plan JSON — be defensive
    try:
        plan = json.loads(_extract_json(content))
        if not isinstance(plan, list):
            plan = [{"step": "search", "tool": "rag_retrieval", "args": {"query": state["user_query"]}}]
    except (json.JSONDecodeError, ValueError):
        logger.warning("Planner returned non-JSON, using default RAG plan")
        plan = [{"step": "search", "tool": "rag_retrieval", "args": {"query": state["user_query"]}}]

    return {
        "plan": plan,
        "current_step": 0,
        "llm_provider": provider,
        "tokens_in": state.get("tokens_in", 0) + resp.get("tokens_in", 0),
        "tokens_out": state.get("tokens_out", 0) + resp.get("tokens_out", 0),
        "llm_calls": [_call_record(resp)],
    }


async def executor_node(state: dict) -> dict:
    """Execute all plan steps, or re-retrieve using refined_query on a critic retry.

    Normal path: runs every step in plan[current_step:], accumulating results.
    Retry path: if refined_query is set, skips the plan and does a single
                rag_retrieval with the refined query, merging new chunks into
                existing ones (deduped by id, capped at 10).
    """
    from agent.tools import TOOL_DISPATCH, rag_retrieval_tool

    user_query = state.get("user_query", "")
    tools_called = list(state.get("tools_called", []))
    tool_results_acc: list[dict] = []
    retrieved_chunks = list(state.get("retrieved_chunks", []))
    sql_results = list(state.get("sql_results", []))
    sql_summary = state.get("sql_summary") or {}
    aux_results = list(state.get("aux_results", []))

    # --- Retry path: re-retrieve with the critic's refined query ---
    refined_query = state.get("refined_query")
    if refined_query:
        if sql_results:
            # sql_results already answer the question — more semantic search can't
            # improve an SQL-grounded answer, and merging in irrelevant chunks only
            # pollutes the context the reporter uses to draft its next answer.
            logger.info("Executor retry path — sql_results already present, skipping re-retrieval")
            return {
                "tool_results": tool_results_acc,
                "tools_called": tools_called,
                "retrieved_chunks": retrieved_chunks,
                "sql_results": sql_results,
                "sql_summary": sql_summary,
                "aux_results": aux_results,
                "refined_query": None,
                "current_step": state.get("current_step", 0),
                "_evidence_unchanged": True,
            }

        logger.info("Executor retry path — refined query: %s", refined_query[:80])
        try:
            result_json = await rag_retrieval_tool(query=refined_query)
            result = json.loads(result_json)
        except Exception as e:
            logger.warning("Retry retrieval failed: %s", e)
            result = {"results": [], "error": str(e)}

        # Merge: chunks the refined query found that are new go first (they are the
        # point of the retry), then the existing ones, capped at what the reporter sees.
        # The old append-then-cap-at-10 put new chunks at positions 9-10, which
        # _build_context (chunks[:8]) never showed, so the reporter redrafted from
        # identical context and the critic re-judged it.
        visible_before = {c.get("id") for c in retrieved_chunks[:MAX_CONTEXT_CHUNKS]}
        known_ids = {c.get("id") for c in retrieved_chunks}
        fresh = [c for c in result.get("results", []) if c.get("id") not in known_ids]
        retrieved_chunks = (fresh + retrieved_chunks)[:MAX_CONTEXT_CHUNKS]
        evidence_unchanged = {c.get("id") for c in retrieved_chunks} <= visible_before

        tools_called.append("rag_retrieval")
        tool_results_acc.append({"step": "retry", "tool": "rag_retrieval", "result": result})

        return {
            "tool_results": tool_results_acc,
            "tools_called": tools_called,
            "retrieved_chunks": retrieved_chunks,
            "sql_results": sql_results,
            "sql_summary": sql_summary,
            "aux_results": aux_results,
            "refined_query": None,  # consumed — clear for next pass
            "current_step": state.get("current_step", 0),
            "_evidence_unchanged": evidence_unchanged,
        }

    # --- Normal path: run all plan steps ---
    plan = state.get("plan", [])
    step_idx = state.get("current_step", 0)

    if step_idx >= len(plan):
        logger.warning("Executor: no plan steps to run (current_step=%d, plan len=%d)", step_idx, len(plan))
        return {"tool_results": [{"error": "No steps in plan"}]}

    # A non-empty plan is a new question: start from empty evidence. These fields
    # are deliberately carried in the checkpoint so an empty-plan follow-up
    # ("summarize that") can reuse them, but merging them into a *new* plan's
    # results leaked the last turn's SQL summary into an unrelated answer.
    retrieved_chunks, sql_results, sql_summary, aux_results = [], [], {}, []

    for i, step in enumerate(plan[step_idx:], start=step_idx):
        tool_name = step.get("tool", "rag_retrieval")
        args = step.get("args", {})
        logger.info("Executing step %d: %s(%s)", i, tool_name, args)

        if tool_name not in TOOL_DISPATCH:
            logger.warning("Unknown tool %r, falling back to rag_retrieval", tool_name)
            tool_name = "rag_retrieval"
            args = {"query": user_query}

        tool_fn = TOOL_DISPATCH[tool_name]
        args = _filter_tool_args(tool_fn, args)
        try:
            result_json = await tool_fn(**args)
            result = json.loads(result_json)
        except TypeError as e:
            # LLM sent unexpected arg names — fall back for retrieval tools
            logger.warning("Step %d bad args for %s (%s), using fallback", i, tool_name, e)
            if tool_name == "rag_retrieval":
                try:
                    result_json = await rag_retrieval_tool(query=user_query)
                    result = json.loads(result_json)
                except Exception as fe:
                    result = {"error": str(fe), "results": []}
            else:
                result = {"error": f"Invalid args for {tool_name}: {e}", "results": []}
        except Exception as e:
            logger.warning("Step %d tool %s raised: %s", i, tool_name, e)
            result = {"error": str(e), "results": []}

        tools_called.append(tool_name)
        tool_results_acc.append({"step": i, "tool": tool_name, "result": result})

        if tool_name == "rag_retrieval" and result.get("results"):
            retrieved_chunks = result["results"]
        elif tool_name == "sql_analytics" and (result.get("results") or result.get("summary")):
            # A zero-row result with a summary is still the answer ("no papers in
            # 2023; the corpus ends in 2018") and must reach the reporter.
            sql_results = result.get("results") or []
            sql_summary = result.get("summary") or {}
        elif result.get("results"):
            # graph_query, web_search, and anything added later. Without this
            # branch their output reached tool_results (the audit trail) and
            # stopped there, so the reporter was asked to answer from a context
            # that never included the rows the tool had just fetched.
            aux_results.append({
                "tool": tool_name,
                "summary": result.get("summary") or {},
                "results": result["results"],
            })

    return {
        "tool_results": tool_results_acc,
        "tools_called": tools_called,
        "retrieved_chunks": retrieved_chunks,
        "sql_results": sql_results,
        "sql_summary": sql_summary,
        "aux_results": aux_results,
        "current_step": len(plan),  # all steps done
        "_evidence_unchanged": False,
    }


async def reporter_node(state: dict) -> dict:
    """Synthesize retrieved context into a draft (and final) answer."""
    from agent.registry import get_gateway
    gw = get_gateway()

    chunks = state.get("retrieved_chunks", [])
    sql = state.get("sql_results", [])
    context = _build_context(chunks, sql, state.get("sql_summary"), state.get("aux_results"))

    messages = [
        {"role": "system", "content": REPORTER_SYSTEM},
        {
            "role": "user",
            "content": f"Query: {state['user_query']}\n\nContext:\n{context}\n\nAnswer using only the context above. Do not introduce information not present in the context.",
        },
    ]

    is_retry = state.get("retry_count", 0) > 0
    resp = await gw.chat(messages, temperature=0.0, max_tokens=REPORTER_MAX_TOKENS, node="reporter", is_retry=is_retry)
    answer = resp.get("content") or "I was unable to generate an answer."
    final_report = answer
    if resp.get("truncated") and resp.get("content"):
        logger.warning("Reporter answer cut off at %d tokens", REPORTER_MAX_TOKENS)
        final_report += TRUNCATED_NOTE  # not in draft_answer: the critic would check it for grounding

    # Build citations from retrieved chunks
    citations = []
    seen: set[str] = set()
    for chunk in chunks[:MAX_CONTEXT_CHUNKS]:
        arxiv_id = chunk.get("arxiv_id", "")
        if arxiv_id and arxiv_id not in seen:
            seen.add(arxiv_id)
            citations.append({
                "arxiv_id": arxiv_id,
                "title": chunk.get("title", ""),
                "authors": chunk.get("authors", []),
                "content": chunk.get("content", "")[:150],
            })

    return {
        "draft_answer": answer,    # read by critic next pass
        "final_report": final_report,    # served if critic PASSes
        "citations": citations,
        "previous_user_query": state.get("user_query"),  # for next turn's planner
        "llm_provider": resp.get("provider"),
        "tokens_in": state.get("tokens_in", 0) + resp.get("tokens_in", 0),
        "tokens_out": state.get("tokens_out", 0) + resp.get("tokens_out", 0),
        "llm_calls": [_call_record(resp)],
    }


def _parse_critic(content: str | None) -> tuple[str, dict]:
    """Return (status, verdict). status: ok | empty | unparsable | invalid.

    Only "ok" carries a usable verdict; callers decide how to fail open.
    """
    if not (content or "").strip():
        return "empty", {}
    try:
        verdict = json.loads(_extract_json(content))
    except (json.JSONDecodeError, ValueError):
        return "unparsable", {}
    if not isinstance(verdict, dict):
        return "unparsable", {}
    v = str(verdict.get("verdict", "")).strip().upper()
    if v not in ("PASS", "RETRY"):
        return "invalid", {}
    verdict["verdict"] = v
    return "ok", verdict


def _deterministic_critic(state: dict, chunks: list, draft: str) -> dict:
    from agent.grounding import check

    query = (state.get("user_query") or "").strip()
    retry_count = state.get("retry_count", 0)
    verdict, why = check(query, draft, chunks[:MAX_CONTEXT_CHUNKS])
    refined = None
    suppressed = False
    if verdict == "RETRY":
        # shortcut: rules can't write a better query; re-search on the question's own content words
        # (differs from the original string). Retry value is unmeasured; see docs/critic_eval.md.
        candidate = " ".join(dict.fromkeys(re.findall(r"[A-Za-z][\w-]{3,}", query)))
        if retry_count < MAX_RETRIES and candidate and candidate != query:
            refined, retry_count = candidate, retry_count + 1
        else:
            verdict, suppressed = "PASS", True
    logger.info("critic_verdict mode=deterministic raw=%s final=%s rules=%s suppressed=%s retry_count=%d",
                "RETRY" if why else "PASS", verdict, why, suppressed, retry_count)
    return {
        "critique": ", ".join(why) or "grounded", "retry_count": retry_count, "refined_query": refined,
        "_critic_verdict": verdict, "critic_raw_verdict": "RETRY" if why else "PASS",
        "critic_status": "ok", "critic_retry_suppressed": suppressed, "llm_calls": [],
    }


async def critic_node(state: dict) -> dict:
    """Evaluate draft answer against retrieved context; issue PASS or RETRY.

    On RETRY, sets refined_query so the executor re-retrieves with a better query.
    The draft_answer (written by reporter) is the real artifact being reviewed.
    """
    from agent.registry import get_gateway
    gw = get_gateway()

    chunks = state.get("retrieved_chunks", [])
    sql = state.get("sql_results", [])
    draft = state.get("draft_answer") or ""
    sql_summary = state.get("sql_summary")
    aux = state.get("aux_results")

    if sql or sql_summary or aux:
        # The critic's only actionable verdict is RETRY, and a retry only ever
        # re-runs rag_retrieval: the executor skips it outright for SQL-grounded
        # answers, and for graph/web answers it would just mix unrelated chunks
        # into a relational result. Live, these queries burned three full
        # reporter+critic round trips each (~90s) to return the first draft.
        logger.info("Critic skipped — answer grounded in SQL/graph/web results")
        return {
            "critique": "grounded in structured tool results; retry cannot add evidence",
            "retry_count": state.get("retry_count", 0),
            "refined_query": None,
            "_critic_verdict": "PASS",
            "llm_calls": [],
        }

    if state.get("plan") == []:
        # The planner chose no tools: a follow-up ("summarize that") or an off-topic message answered
        # from the conversation. Grounding it against the previous turn's chunks always fails, and the
        # retry then re-retrieves on the follow-up's literal text and puts those junk chunks first
        # (2026-12-06: every such turn retried 1-2 times; RAGAS context_precision 0.655).
        logger.info("Critic skipped — planner chose no tools, nothing to re-retrieve")
        return {
            "critique": "no retrieval planned for this turn; retry cannot add evidence",
            "retry_count": state.get("retry_count", 0),
            "refined_query": None,
            "_critic_verdict": "PASS",
            "llm_calls": [],
        }

    if CRITIC_MODE != "llm":
        return _deterministic_critic(state, chunks, draft)

    context = _build_context(chunks, sql, sql_summary, aux)

    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Query: {state['user_query']}\n\n"
                f"Draft answer:\n{draft[:CRITIC_DRAFT_CHARS]}\n\n"
                # The critic used to see context[:1200] while the reporter saw all of
                # it. On any SQL query returning more than a handful of rows that cut
                # landed mid-array, so the critic "checked" the draft's totals against
                # a fragment, always found a mismatch, and issued RETRY every pass
                # until MAX_RETRIES — three extra reporter+critic round trips per
                # query, guaranteed, for a draft that was fine. Grounding checks need
                # the same evidence the draft was written from.
                f"Retrieved context:\n{_critic_context(context, sql_summary)}"
            ),
        },
    ]

    is_retry = state.get("retry_count", 0) > 0
    critic_model = getattr(gw, "critic_model", None)
    # 512, not 256: gpt-oss spends max_tokens on hidden reasoning before the JSON,
    # and an under-budgeted call returns empty content — which used to parse as PASS,
    # silently turning the Critic off. One bigger, uncached retry before giving up.
    resp = await gw.chat(messages, model=critic_model, temperature=0.0, max_tokens=512,
                         node="critic", is_retry=is_retry)
    status, verdict = _parse_critic(resp.get("content"))
    if status == "empty":
        resp = await gw.chat(messages, model=critic_model, temperature=0.0, max_tokens=1024,
                             cache=False, node="critic", is_retry=is_retry)
        status, verdict = _parse_critic(resp.get("content"))
    if status != "ok":
        # Fail open (a broken Critic must not block an answer) but loudly, and with
        # a status the eval and dashboards can count.
        logger.warning("Critic degraded (%s) on model %s — defaulting to PASS", status, resp.get("model"))
        verdict = {"verdict": "PASS", "reason": f"critic {status}, proceeding", "refined_query": None}

    retry_count = state.get("retry_count", 0)
    new_refined_query: str | None = None
    raw_verdict = verdict["verdict"]
    final_verdict = raw_verdict
    suppressed = False

    if final_verdict == "RETRY" and retry_count < MAX_RETRIES:
        candidate = (verdict.get("refined_query") or "").strip()
        current_query = (state.get("user_query") or "").strip()
        if candidate and candidate != current_query:
            retry_count += 1
            new_refined_query = candidate
            logger.info(
                "Critic RETRY (%d/%d): %s — refined query: %s",
                retry_count, MAX_RETRIES, verdict.get("reason", ""), candidate[:80],
            )
        else:
            # No distinct refined query — rag_retrieval is deterministic, so
            # retrying with the same (or no) query would repeat the exact same
            # search and can never produce a different result. Treat as PASS
            # instead of burning a full retry cycle for zero possible benefit.
            logger.info(
                "Critic RETRY requested but refined_query is empty or identical "
                "to the original — treating as PASS"
            )
            final_verdict = "PASS"
            suppressed = True
    else:
        logger.info("Critic PASS: %s", verdict.get("reason", ""))

    # One greppable line per verdict: raw verdict, what the graph acts on, retry
    # count, and whether a RETRY was collapsed to PASS.
    logger.info(
        "critic_verdict raw=%s final=%s status=%s suppressed=%s retry_count=%d model=%s",
        raw_verdict, final_verdict, status, suppressed, retry_count, resp.get("model"),
    )

    return {
        "critique": verdict.get("reason", ""),
        "retry_count": retry_count,
        "refined_query": new_refined_query,
        "tokens_in": state.get("tokens_in", 0) + resp.get("tokens_in", 0),
        "tokens_out": state.get("tokens_out", 0) + resp.get("tokens_out", 0),
        "_critic_verdict": final_verdict,
        "critic_raw_verdict": raw_verdict,
        "critic_status": status,
        "critic_retry_suppressed": suppressed,
        "llm_calls": [_call_record(resp)],
    }
