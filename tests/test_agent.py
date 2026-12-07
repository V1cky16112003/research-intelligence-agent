from __future__ import annotations

"""Tests for the LangGraph agent graph — all LLM/DB calls mocked."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_planner_creates_plan():
    from agent.nodes import planner_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '[{"step": "search papers", "tool": "rag_retrieval", "args": {"query": "transformers"}}]',
        "provider": "groq",
        "tokens_in": 50,
        "tokens_out": 30,
    })
    set_gateway(mock_gw)
    state = {"user_query": "Who are the co-authors of Yoshua Bengio?", "session_id": "s1",
             "tokens_in": 0, "tokens_out": 0}
    result = await planner_node(state)
    assert len(result["plan"]) == 1
    assert result["plan"][0]["tool"] == "rag_retrieval"
    assert result["llm_provider"] == "groq"


@pytest.mark.asyncio
async def test_planner_handles_bad_json():
    from agent.nodes import planner_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": "not valid json at all",
        "provider": "gemini",
        "tokens_in": 10,
        "tokens_out": 5,
    })
    set_gateway(mock_gw)
    state = {"user_query": "how many papers are there", "session_id": "s1",
             "tokens_in": 0, "tokens_out": 0}
    result = await planner_node(state)
    # Falls back to default RAG plan
    assert len(result["plan"]) >= 1
    assert result["plan"][0]["tool"] == "rag_retrieval"


@pytest.mark.asyncio
async def test_executor_calls_tool():
    import json

    from agent.nodes import executor_node
    mock_result = json.dumps({
        "tool": "rag_retrieval",
        "results": [{"content": "chunk", "arxiv_id": "2024.001", "title": "Test"}],
        "count": 1,
    })
    with patch("agent.tools.TOOL_DISPATCH", {"rag_retrieval": AsyncMock(return_value=mock_result)}):
        state = {
            "user_query": "test",
            "plan": [{"step": "search", "tool": "rag_retrieval", "args": {"query": "test"}}],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [],
            "sql_results": [],
        }
        result = await executor_node(state)
        assert "rag_retrieval" in result["tools_called"]
        assert len(result["retrieved_chunks"]) == 1


@pytest.mark.asyncio
async def test_critic_returns_pass():
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '{"verdict": "PASS", "reason": "sufficient context", "refined_query": null}',
        "provider": "groq",
        "tokens_in": 20,
        "tokens_out": 10,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "test",
        "draft_answer": "Transformers use self-attention.",
        "retrieved_chunks": [{"content": "some content"}],
        "sql_results": [],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS"
    assert result["retry_count"] == 0
    assert result["refined_query"] is None


@pytest.mark.asyncio
async def test_reporter_produces_answer():
    from agent.nodes import reporter_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": "Transformers use self-attention mechanisms. Sources: [2017.1234]",
        "provider": "groq",
        "tokens_in": 100,
        "tokens_out": 80,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "What are transformers?",
        "retrieved_chunks": [{"content": "attention is all you need", "arxiv_id": "2017.1234", "title": "Attention", "authors": ["Vaswani"]}],
        "sql_results": [],
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await reporter_node(state)
    assert result["final_report"] is not None
    assert len(result["citations"]) == 1
    assert result["citations"][0]["arxiv_id"] == "2017.1234"
    # Persisted for the next turn's planner (via the checkpointer) so a
    # follow-up like "summarize that" can be recognized as referring to this query.
    assert result["previous_user_query"] == "What are transformers?"


# ---------------------------------------------------------------------------
# New tests — robustness and real critic loop
# ---------------------------------------------------------------------------

def test_build_context_does_not_truncate_sql_results_to_ten():
    """_build_context must include SQL rows beyond the 10th — SQL analytics
    queries are ordered most-recent-first, so silently truncating to 10 rows
    drops exactly the older time periods a user might be asking about (e.g.
    "papers per month in 2023" when the 10 most recent rows are all 2025-2026).
    The underlying SQL query already bounds row count via LIMIT, so no
    additional truncation is needed here."""
    from agent.nodes import _build_context
    sql_rows = [{"month": f"2023-{i:02d}", "count": i} for i in range(1, 16)]  # 15 rows
    context = _build_context([], sql_rows)
    assert "2023-15" in context  # the 15th row must not be dropped


def test_extract_json_bare_object():
    """_extract_json pulls out a bare JSON object."""
    from agent.nodes import _extract_json
    text = '{"verdict": "PASS", "reason": "ok"}'
    assert json.loads(_extract_json(text))["verdict"] == "PASS"


def test_extract_json_fenced():
    """_extract_json handles markdown code fences."""
    from agent.nodes import _extract_json
    text = '```json\n{"verdict": "RETRY", "reason": "vague"}\n```'
    assert json.loads(_extract_json(text))["verdict"] == "RETRY"


def test_extract_json_array():
    """_extract_json handles JSON arrays (planner output)."""
    from agent.nodes import _extract_json
    text = 'Here is the plan:\n```\n[{"step": "search", "tool": "rag_retrieval"}]\n```'
    parsed = json.loads(_extract_json(text))
    assert isinstance(parsed, list)
    assert parsed[0]["tool"] == "rag_retrieval"


@pytest.mark.asyncio
async def test_reporter_sets_draft_answer():
    """Reporter writes draft_answer as well as final_report."""
    from agent.nodes import reporter_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": "This is the draft answer.",
        "provider": "groq",
        "tokens_in": 50,
        "tokens_out": 30,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "What is BERT?",
        "retrieved_chunks": [],
        "sql_results": [],
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await reporter_node(state)
    assert result["draft_answer"] == "This is the draft answer."
    assert result["final_report"] == "This is the draft answer."


@pytest.mark.asyncio
async def test_critic_sees_draft_and_sets_refined_query():
    """Critic RETRY response sets refined_query and increments retry_count."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '{"verdict": "RETRY", "reason": "too vague", "refined_query": "BERT masked language model pretraining"}',
        "provider": "groq",
        "tokens_in": 30,
        "tokens_out": 20,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "What is BERT?",
        "draft_answer": "BERT is a language model.",
        "retrieved_chunks": [{"content": "some context", "title": "BERT paper", "arxiv_id": "1810.04805"}],
        "sql_results": [],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "RETRY"
    assert result["retry_count"] == 1
    assert result["refined_query"] == "BERT masked language model pretraining"


@pytest.mark.asyncio
async def test_critic_retry_exhausted_becomes_pass():
    """Critic RETRY is ignored when retry_count already at MAX_RETRIES."""
    from agent.nodes import MAX_RETRIES, critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '{"verdict": "RETRY", "reason": "still vague", "refined_query": "something"}',
        "provider": "groq",
        "tokens_in": 20,
        "tokens_out": 10,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "test",
        "draft_answer": "Some answer.",
        "retrieved_chunks": [],
        "sql_results": [],
        "retry_count": MAX_RETRIES,  # already exhausted
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    # Verdict is RETRY but retry_count is not incremented and refined_query stays None
    assert result["_critic_verdict"] == "RETRY"
    assert result["retry_count"] == MAX_RETRIES
    assert result["refined_query"] is None


@pytest.mark.asyncio
async def test_executor_runs_all_steps():
    """Executor runs every step in the plan, not just the first."""
    from agent.nodes import executor_node
    rag_result = json.dumps({"tool": "rag_retrieval", "results": [{"content": "chunk", "id": 1}], "count": 1})
    sql_result = json.dumps({"tool": "sql_analytics", "results": [{"count": 42}], "count": 1})
    mock_rag = AsyncMock(return_value=rag_result)
    mock_sql = AsyncMock(return_value=sql_result)
    with patch("agent.tools.TOOL_DISPATCH", {"rag_retrieval": mock_rag, "sql_analytics": mock_sql}):
        state = {
            "user_query": "test",
            "plan": [
                {"step": "retrieve", "tool": "rag_retrieval", "args": {"query": "test"}},
                {"step": "stats", "tool": "sql_analytics", "args": {"query_type": "papers_by_month"}},
            ],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [],
            "sql_results": [],
            "refined_query": None,
        }
        result = await executor_node(state)
    assert "rag_retrieval" in result["tools_called"]
    assert "sql_analytics" in result["tools_called"]
    assert len(result["retrieved_chunks"]) == 1
    assert len(result["sql_results"]) == 1


@pytest.mark.asyncio
async def test_executor_handles_bad_args():
    """Executor recovers from TypeError (bad LLM-planned args) without raising."""
    from agent.nodes import executor_node
    rag_fallback = json.dumps({"tool": "rag_retrieval", "results": [{"content": "fallback", "id": 99}], "count": 1})

    def bad_tool(**kwargs):
        raise TypeError("unexpected keyword argument 'q'")

    with patch("agent.tools.TOOL_DISPATCH", {"rag_retrieval": AsyncMock(side_effect=TypeError("bad arg"))}):
        with patch("agent.tools.rag_retrieval_tool", AsyncMock(return_value=rag_fallback)):
            state = {
                "user_query": "test fallback",
                "plan": [{"step": "search", "tool": "rag_retrieval", "args": {"q": "wrong key"}}],
                "current_step": 0,
                "tools_called": [],
                "retrieved_chunks": [],
                "sql_results": [],
                "refined_query": None,
            }
            # Should not raise
            result = await executor_node(state)
    assert "rag_retrieval" in result["tools_called"]


@pytest.mark.asyncio
async def test_executor_handles_malformed_tool_json():
    """Executor records an error but does not crash when tool returns invalid JSON."""
    from agent.nodes import executor_node

    async def bad_json_tool(**kwargs):
        return "this is not json {"

    with patch("agent.tools.TOOL_DISPATCH", {"rag_retrieval": bad_json_tool}):
        state = {
            "user_query": "test",
            "plan": [{"step": "search", "tool": "rag_retrieval", "args": {"query": "test"}}],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [],
            "sql_results": [],
            "refined_query": None,
        }
        result = await executor_node(state)
    # The step recorded an error result and the executor did not raise
    assert len(result["tool_results"]) == 1
    assert "error" in result["tool_results"][0]["result"]


@pytest.mark.asyncio
async def test_executor_retry_path_merges_chunks():
    """Executor retry path merges new chunks into existing, deduped by id."""
    from agent.nodes import executor_node
    new_chunk = {"id": 2, "content": "new chunk", "arxiv_id": "2024.002"}
    rag_result = json.dumps({"tool": "rag_retrieval", "results": [new_chunk], "count": 1})

    with patch("agent.tools.rag_retrieval_tool", AsyncMock(return_value=rag_result)):
        state = {
            "user_query": "test",
            "plan": [],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [{"id": 1, "content": "existing chunk"}],
            "sql_results": [],
            "refined_query": "BERT pretraining objectives",
        }
        result = await executor_node(state)

    # Both chunks present, refined_query cleared
    assert len(result["retrieved_chunks"]) == 2
    ids = {c["id"] for c in result["retrieved_chunks"]}
    assert ids == {1, 2}
    assert result["refined_query"] is None


@pytest.mark.asyncio
async def test_critic_retry_with_identical_refined_query_becomes_pass():
    """Critic RETRY is downgraded to PASS when refined_query equals the original
    query — retrying with an unchanged query would repeat the exact same
    deterministic vector search and can never produce a different result."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '{"verdict": "RETRY", "reason": "vague", "refined_query": "What is BERT?"}',
        "provider": "groq",
        "tokens_in": 20,
        "tokens_out": 10,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "What is BERT?",
        "draft_answer": "BERT is a language model.",
        "retrieved_chunks": [],
        "sql_results": [],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS"
    assert result["retry_count"] == 0
    assert result["refined_query"] is None


@pytest.mark.asyncio
async def test_critic_retry_with_empty_refined_query_becomes_pass():
    """Critic RETRY with no refined_query at all is downgraded to PASS instead
    of falling back to the original query (which would be an equally futile
    identical retry)."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": '{"verdict": "RETRY", "reason": "vague", "refined_query": null}',
        "provider": "groq",
        "tokens_in": 20,
        "tokens_out": 10,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "What is BERT?",
        "draft_answer": "BERT is a language model.",
        "retrieved_chunks": [],
        "sql_results": [],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS"
    assert result["retry_count"] == 0
    assert result["refined_query"] is None


@pytest.mark.asyncio
async def test_executor_retry_path_skips_retrieval_when_sql_results_present():
    """Executor retry path must not re-run rag_retrieval when sql_results are
    already populated — more semantic search can't improve an SQL-grounded
    answer, and merging in irrelevant chunks only pollutes the context the
    reporter uses to draft its next answer."""
    from agent.nodes import executor_node

    never_call = AsyncMock(side_effect=AssertionError("rag_retrieval_tool should not be called"))
    with patch("agent.tools.rag_retrieval_tool", never_call):
        state = {
            "user_query": "How many cs.LG papers were published per month in 2023?",
            "plan": [],
            "current_step": 1,
            "tools_called": ["sql_analytics"],
            "retrieved_chunks": [],
            "sql_results": [{"month": "2023-01", "count": 42}],
            "refined_query": "cs.LG paper counts 2023",
        }
        result = await executor_node(state)

    never_call.assert_not_called()
    assert result["sql_results"] == [{"month": "2023-01", "count": 42}]
    assert result["retrieved_chunks"] == []
    assert result["refined_query"] is None
    assert "rag_retrieval" not in result["tools_called"]


def test_cache_key_varies_with_max_tokens():
    """Gateway cache key differs when max_tokens changes."""
    from agent.gateway import LLMGateway
    gw = LLMGateway(groq_api_key="x", nvidia_api_key="z", gemini_api_key="y")
    messages = [{"role": "user", "content": "hello"}]
    key1 = gw._cache_key("model", messages, 0.1, 512, None)
    key2 = gw._cache_key("model", messages, 0.1, 1024, None)
    assert key1 != key2


def test_cache_key_varies_with_tools():
    """Gateway cache key differs when tools list changes."""
    from agent.gateway import LLMGateway
    gw = LLMGateway(groq_api_key="x", nvidia_api_key="z", gemini_api_key="y")
    messages = [{"role": "user", "content": "hello"}]
    key_no_tools = gw._cache_key("model", messages, 0.1, 512, None)
    key_with_tools = gw._cache_key("model", messages, 0.1, 512, [{"type": "function"}])
    assert key_no_tools != key_with_tools


@pytest.mark.asyncio
async def test_planner_includes_previous_query_for_followups():
    """When previous_user_query is set (carried over from last turn via the
    checkpointer), the planner's prompt must surface it so the LLM can recognize
    a pronoun-style follow-up instead of searching for words in the follow-up
    itself (observed live: "summarize that" searched for "summarize" as a topic
    and silently replaced good context with irrelevant results)."""
    from agent.nodes import planner_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock(return_value={
        "content": "[]", "provider": "groq", "tokens_in": 10, "tokens_out": 5,
    })
    set_gateway(mock_gw)
    state = {
        "user_query": "Can you summarize that in one sentence?",
        "previous_user_query": "What are the key findings on attention mechanisms in transformers?",
        "session_id": "s1", "tokens_in": 0, "tokens_out": 0,
    }
    result = await planner_node(state)

    assert result["plan"] == []
    sent_content = mock_gw.chat.call_args[0][0][1]["content"]
    assert "attention mechanisms in transformers" in sent_content
    assert "Can you summarize that" in sent_content


def test_planner_prompt_mentions_graph_query():
    """graph_query is registered in TOOL_DISPATCH but was missing from the planner's
    tool list, so the planner could never select it even for queries its Cypher
    templates answer correctly (e.g. "papers in category cs.CL")."""
    from agent.nodes import PLANNER_SYSTEM
    from agent.tools import TOOL_DISPATCH

    assert "graph_query" in TOOL_DISPATCH
    assert "graph_query" in PLANNER_SYSTEM
    for template in ("papers_by_author", "coauthors", "papers_by_category"):
        assert template in PLANNER_SYSTEM


# ---------------------------------------------------------------------------
# Context construction — the reporter must be handed the totals, and the critic
# must be shown the same evidence the reporter wrote from.
# ---------------------------------------------------------------------------

def test_build_context_puts_the_authoritative_totals_before_the_rows():
    """The reporter answered "how many papers?" with 3,098 for a 50,000-paper corpus
    because the context gave it rows to add up and no total. The summary comes first
    and is labelled authoritative so it is read as the answer, not as more data."""
    from agent.nodes import _build_context

    rows = [{"month": "2015-01-01", "paper_count": 120}]
    context = _build_context([], rows, {"total_papers": 50000})

    assert context.index("50000") < context.index("120")
    assert "authoritative" in context.lower()


def test_build_context_without_summary_is_unchanged():
    from agent.nodes import _build_context

    context = _build_context([], [{"paper_count": 5}])
    assert "SQL Analytics Results" in context
    assert "authoritative" not in context.lower()


def test_critic_context_keeps_the_summary_whole_when_truncating():
    """The critic used to receive a blind context[:1200]. On any SQL result larger
    than a few rows that cut landed mid-array, so it compared the draft's totals to a
    fragment, always found a mismatch, and issued RETRY every pass until MAX_RETRIES
    — three wasted reporter+critic round trips on a correct draft."""
    from agent.nodes import CRITIC_CONTEXT_CHARS, _build_context, _critic_context

    rows = [{"month": f"2015-{m:02d}-01", "paper_count": m * 7} for m in range(1, 13)] * 40
    summary = {"total_papers": 50000, "months_covered": 134}
    context = _build_context([], rows, summary)
    assert len(context) > CRITIC_CONTEXT_CHARS  # the situation that broke it

    reviewed = _critic_context(context, summary)

    assert "50000" in reviewed          # the number under review survives the cut
    assert "truncated" in reviewed.lower()  # and the cut is declared, not silent
    assert len(reviewed) <= CRITIC_CONTEXT_CHARS


def test_critic_context_passes_short_context_through_untouched():
    from agent.nodes import _critic_context

    assert _critic_context("short context", {"total_papers": 1}) == "short context"


# ---------------------------------------------------------------------------
# aux_results: graph_query / web_search output must reach the reporter.
#
# Regression guard. The executor routed only rag_retrieval and sql_analytics
# into the state keys _build_context reads; graph_query and web_search results
# were appended to tool_results (audit only) and dropped. Live symptom: asked
# "who are Yoshua Bengio's co-authors", graph_query returned 20 rows and the
# reporter answered "the provided context does not contain any information
# about Yoshua Bengio's co-authors". The tool call succeeded, the audit log
# showed it succeeding, and the answer was still empty.
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_executor_routes_graph_results_into_aux_results():
    from agent.nodes import executor_node

    rows = [{"coauthor": "Courville Aaron", "shared_papers": 42}]
    payload = json.dumps({
        "tool": "graph_query", "results": rows,
        "summary": {"author": "Yoshua Bengio", "source": "postgres"}, "count": 1,
    })
    state = {
        "user_query": "who are Bengio's co-authors?",
        "plan": [{"step": "s", "tool": "graph_query",
                  "args": {"query_type": "coauthors", "value": "Yoshua Bengio"}}],
        "current_step": 0,
    }
    with patch.dict("agent.tools.TOOL_DISPATCH",
                    {"graph_query": AsyncMock(return_value=payload)}):
        out = await executor_node(state)

    assert out["aux_results"] == [
        {"tool": "graph_query",
         "summary": {"author": "Yoshua Bengio", "source": "postgres"},
         "results": rows}
    ]


@pytest.mark.asyncio
async def test_executor_routes_web_search_results_into_aux_results():
    from agent.nodes import executor_node

    rows = [{"title": "A result", "url": "https://example.com", "snippet": "..."}]
    payload = json.dumps({"tool": "web_search", "results": rows, "count": 1})
    state = {
        "user_query": "latest news",
        "plan": [{"step": "s", "tool": "web_search", "args": {"query": "latest news"}}],
        "current_step": 0,
    }
    with patch.dict("agent.tools.TOOL_DISPATCH",
                    {"web_search": AsyncMock(return_value=payload)}):
        out = await executor_node(state)

    assert out["aux_results"][0]["tool"] == "web_search"
    assert out["aux_results"][0]["results"] == rows


def test_build_context_renders_graph_results_for_the_reporter():
    from agent.nodes import _build_context

    context = _build_context([], [], None, [{
        "tool": "graph_query",
        "summary": {"author": "Yoshua Bengio", "total_papers": 206},
        "results": [{"coauthor": "Courville Aaron", "shared_papers": 42}],
    }])

    assert "Knowledge Graph Results" in context
    assert "Courville Aaron" in context
    assert "206" in context
    assert context != "No relevant context found in corpus."


def test_build_context_bounds_aux_rows():
    """web_search is an external feed; the context builder caps it itself."""
    from agent.nodes import MAX_AUX_ROWS, _build_context

    rows = [{"title": f"result {i}"} for i in range(MAX_AUX_ROWS + 40)]
    context = _build_context([], [], None, [{"tool": "web_search", "results": rows}])

    assert f"result {MAX_AUX_ROWS - 1}" in context
    assert f"result {MAX_AUX_ROWS}" not in context


def test_build_context_skips_aux_entries_with_no_rows():
    """A failed tool must not add an empty heading the reporter could cite."""
    from agent.nodes import _build_context

    context = _build_context([], [], None, [{"tool": "graph_query", "results": []}])
    assert context == "No relevant context found in corpus."


@pytest.mark.asyncio
async def test_critic_skips_llm_when_sql_results_present():
    """A retry cannot add evidence to an SQL-grounded answer (the executor skips
    re-retrieval), so the critic must PASS without spending an LLM call."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock()
    set_gateway(mock_gw)
    state = {
        "user_query": "How many papers per year?",
        "draft_answer": "2017: 13512",
        "retrieved_chunks": [],
        "sql_results": [{"year": 2017, "count": 13512}],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS"
    assert result["refined_query"] is None
    assert result["llm_calls"] == []
    mock_gw.chat.assert_not_called()


@pytest.mark.asyncio
async def test_critic_skips_llm_when_aux_results_present():
    """Graph/web results are not improved by a RAG re-retrieval either."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock()
    set_gateway(mock_gw)
    state = {
        "user_query": "Who are Yoshua Bengio's co-authors?",
        "draft_answer": "Aaron Courville (42)",
        "retrieved_chunks": [],
        "sql_results": [],
        "aux_results": [{"tool": "graph_query", "summary": {}, "results": [{"coauthor": "Aaron Courville"}]}],
        "retry_count": 0,
        "tokens_in": 0,
        "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS"
    mock_gw.chat.assert_not_called()


@pytest.mark.asyncio
async def test_executor_retry_with_no_new_chunks_flags_unchanged():
    """A re-retrieval that returns only chunks already in context changes nothing,
    so the graph must end instead of re-running reporter + critic on it."""
    from agent.graph import _after_executor
    from agent.nodes import executor_node
    rag_result = json.dumps({"tool": "rag_retrieval", "results": [{"id": 1, "content": "dup"}], "count": 1})

    with patch("agent.tools.rag_retrieval_tool", AsyncMock(return_value=rag_result)):
        state = {
            "user_query": "test",
            "plan": [],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [{"id": 1, "content": "existing chunk"}],
            "sql_results": [],
            "refined_query": "something more specific",
        }
        result = await executor_node(state)

    assert result["_evidence_unchanged"] is True
    assert _after_executor({**state, **result}) == "end"


@pytest.mark.asyncio
async def test_executor_retry_with_new_chunks_continues_to_reporter():
    from agent.graph import _after_executor
    from agent.nodes import executor_node
    rag_result = json.dumps({"tool": "rag_retrieval", "results": [{"id": 2, "content": "new"}], "count": 1})

    with patch("agent.tools.rag_retrieval_tool", AsyncMock(return_value=rag_result)):
        state = {
            "user_query": "test",
            "plan": [],
            "current_step": 0,
            "tools_called": [],
            "retrieved_chunks": [{"id": 1, "content": "existing chunk"}],
            "sql_results": [],
            "refined_query": "something more specific",
        }
        result = await executor_node(state)

    assert result["_evidence_unchanged"] is False
    assert _after_executor({**state, **result}) == "reporter"


@pytest.mark.asyncio
async def test_executor_keeps_empty_sql_summary():
    """A zero-row SQL answer is still an answer: its summary must reach the
    reporter instead of being dropped in favour of unrelated RAG chunks."""
    from agent.nodes import _build_context, executor_node
    sql_json = json.dumps({"tool": "sql_analytics", "results": [], "count": 0,
                           "summary": {"total_papers": 0, "corpus_coverage": "2007-04-01 to 2018-05-16"}})
    with patch.dict("agent.tools.TOOL_DISPATCH", {"sql_analytics": AsyncMock(return_value=sql_json)}):
        result = await executor_node({
            "user_query": "cs.LG per month in 2023", "plan": [{"tool": "sql_analytics", "args": {}}],
            "current_step": 0, "tools_called": [], "retrieved_chunks": [], "sql_results": [],
        })
    assert result["sql_summary"]["corpus_coverage"] == "2007-04-01 to 2018-05-16"
    assert "2018-05-16" in _build_context([], [], result["sql_summary"])


@pytest.mark.asyncio
async def test_critic_skips_llm_when_only_sql_summary_present():
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock()
    set_gateway(mock_gw)
    result = await critic_node({
        "user_query": "q", "draft_answer": "none in 2023", "retrieved_chunks": [{"id": 1}],
        "sql_results": [], "sql_summary": {"total_papers": 0}, "retry_count": 0,
    })
    assert result["_critic_verdict"] == "PASS"
    mock_gw.chat.assert_not_called()


@pytest.mark.asyncio
async def test_executor_new_plan_drops_previous_turn_context():
    """Last turn's SQL summary must not leak into a new question's context —
    live, a co-author question was answered next to a stale "2023" SQL summary,
    and the follow-up "summarize that" summarized the wrong turn."""
    from agent.nodes import executor_node
    graph_json = json.dumps({"tool": "graph_query", "results": [{"coauthor": "X"}], "summary": {}})
    with patch.dict("agent.tools.TOOL_DISPATCH", {"graph_query": AsyncMock(return_value=graph_json)}):
        result = await executor_node({
            "user_query": "Hinton co-authors", "plan": [{"tool": "graph_query", "args": {}}],
            "current_step": 0, "tools_called": [],
            "retrieved_chunks": [{"id": 9}], "sql_results": [{"n": 1}],
            "sql_summary": {"filter_year": 2023}, "aux_results": [{"tool": "graph_query", "results": [{"old": 1}]}],
        })
    assert result["sql_summary"] == {}
    assert result["sql_results"] == []
    assert result["retrieved_chunks"] == []
    assert result["aux_results"] == [{"tool": "graph_query", "summary": {}, "results": [{"coauthor": "X"}]}]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [
    "How does multi-head attention work?",
    "Explain contrastive learning for image representations",
])
async def test_planner_skips_llm_for_plain_search(query):
    from agent.nodes import planner_node
    from agent.registry import set_gateway
    mock_gw = MagicMock()
    mock_gw.chat = AsyncMock()
    set_gateway(mock_gw)
    result = await planner_node({"user_query": query, "session_id": "s1", "tokens_in": 0, "tokens_out": 0})
    assert result["plan"] == [{"step": "search papers", "tool": "rag_retrieval", "args": {"query": query}}]
    assert result["llm_calls"] == []
    mock_gw.chat.assert_not_awaited()


@pytest.mark.parametrize("query", [
    "How many papers are in the corpus?",
    "Who has Yoshua Bengio worked with?",
    "Find the paper titled Attention Is All You Need",
    "What does 1706.03762 propose?",
    "latest work on diffusion models",
])
def test_planner_keeps_llm_for_tool_hints(query):
    from agent.nodes import _is_plain_search
    assert _is_plain_search({"user_query": query}) is False


def test_planner_keeps_llm_for_followups():
    from agent.nodes import _is_plain_search
    assert _is_plain_search({"user_query": "explain it simply", "previous_user_query": "what is attention?"}) is False


@pytest.mark.asyncio
async def test_executor_retry_puts_new_chunks_where_the_reporter_sees_them():
    """Chunks past MAX_CONTEXT_CHUNKS are never rendered, so a retry that only appended
    new ones beyond the cap changed nothing visible. New chunks must lead."""
    from agent.nodes import MAX_CONTEXT_CHUNKS, executor_node
    existing = [{"id": i, "content": f"old {i}"} for i in range(MAX_CONTEXT_CHUNKS)]
    rag_result = json.dumps({"tool": "rag_retrieval", "results": [{"id": 99, "content": "new"}]})
    with patch("agent.tools.rag_retrieval_tool", AsyncMock(return_value=rag_result)):
        result = await executor_node({
            "user_query": "t", "plan": [], "current_step": 0, "tools_called": [],
            "retrieved_chunks": existing, "sql_results": [], "refined_query": "more specific",
        })
    assert result["retrieved_chunks"][0]["id"] == 99
    assert len(result["retrieved_chunks"]) == MAX_CONTEXT_CHUNKS
    assert result["_evidence_unchanged"] is False


def _critic_state():
    return {
        "user_query": "What is BERT?", "draft_answer": "BERT is a language model.",
        "retrieved_chunks": [{"content": "ctx", "title": "BERT", "arxiv_id": "1810.04805"}],
        "sql_results": [], "retry_count": 0, "tokens_in": 0, "tokens_out": 0,
    }


@pytest.mark.asyncio
async def test_critic_empty_reply_is_retried_then_reported_degraded_not_silent_pass():
    """gpt-oss can burn max_tokens on reasoning and return "". That used to parse as
    PASS with no trace. Now: one bigger uncached retry, then a loud fail-open."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock(critic_model="openai/gpt-oss-20b")
    mock_gw.chat = AsyncMock(return_value={"content": "", "provider": "groq", "model": "x", "tokens_in": 1, "tokens_out": 1})
    set_gateway(mock_gw)
    result = await critic_node(_critic_state())
    assert mock_gw.chat.await_count == 2
    assert mock_gw.chat.await_args_list[0].kwargs["model"] == "openai/gpt-oss-20b"
    assert mock_gw.chat.await_args_list[1].kwargs["max_tokens"] > mock_gw.chat.await_args_list[0].kwargs["max_tokens"]
    assert result["critic_status"] == "empty"
    assert result["_critic_verdict"] == "PASS"


@pytest.mark.asyncio
async def test_critic_empty_then_good_reply_uses_the_second_call():
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    good = {"content": '{"verdict": "RETRY", "reason": "r", "refined_query": "BERT pretraining"}', "provider": "groq", "tokens_in": 1, "tokens_out": 1}
    mock_gw = MagicMock(critic_model="m")
    mock_gw.chat = AsyncMock(side_effect=[{"content": "", "provider": "groq", "tokens_in": 1, "tokens_out": 1}, good])
    set_gateway(mock_gw)
    result = await critic_node(_critic_state())
    assert result["critic_status"] == "ok" and result["critic_raw_verdict"] == "RETRY"


@pytest.mark.asyncio
async def test_critic_records_raw_retry_even_when_collapsed_to_pass():
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock(critic_model="m")
    mock_gw.chat = AsyncMock(return_value={"content": '{"verdict": "RETRY", "reason": "r", "refined_query": null}', "provider": "groq", "tokens_in": 1, "tokens_out": 1})
    set_gateway(mock_gw)
    result = await critic_node(_critic_state())
    assert (result["critic_raw_verdict"], result["_critic_verdict"], result["critic_retry_suppressed"]) == ("RETRY", "PASS", True)


@pytest.mark.asyncio
async def test_critic_unparsable_reply_is_flagged():
    from agent.nodes import critic_node
    from agent.registry import set_gateway
    mock_gw = MagicMock(critic_model="m")
    mock_gw.chat = AsyncMock(return_value={"content": "I think it is fine", "provider": "groq", "tokens_in": 1, "tokens_out": 1})
    set_gateway(mock_gw)
    result = await critic_node(_critic_state())
    assert result["critic_status"] == "unparsable" and result["_critic_verdict"] == "PASS"


@pytest.fixture(autouse=True)
def _llm_critic(monkeypatch):
    import agent.nodes as n
    monkeypatch.setattr(n, "CRITIC_MODE", "llm")


@pytest.mark.asyncio
async def test_deterministic_critic_default_makes_no_llm_call(monkeypatch):
    import agent.nodes as n
    from agent.registry import set_gateway
    monkeypatch.setattr(n, "CRITIC_MODE", "deterministic")
    gw = MagicMock()
    gw.chat = AsyncMock()
    set_gateway(gw)
    st = _critic_state()
    st["draft_answer"] = "BERT is a language model [5]."
    r = await n.critic_node(st)
    gw.chat.assert_not_called()
    assert r["_critic_verdict"] == "RETRY" and r["refined_query"] and r["llm_calls"] == []
    st["draft_answer"] = "BERT is a language model, and the context ctx supports it [1]."
    assert (await n.critic_node(st))["_critic_verdict"] == "PASS"


@pytest.mark.asyncio
async def test_critic_passes_without_retrying_when_the_planner_chose_no_tools():
    """A follow-up answered from history must not be retried: the retry re-retrieves on the literal
    follow-up text ("summarize that") and puts junk chunks first."""
    from agent.nodes import critic_node
    from agent.registry import set_gateway

    set_gateway(MagicMock())
    state = {
        "user_query": "Summarize that in one sentence.", "plan": [], "retry_count": 0,
        "draft_answer": "ViT splits an image into patches and feeds them to a transformer. 12345 is invented.",
        "retrieved_chunks": [{"id": 1, "title": "t", "content": "unrelated text about something else entirely"}],
        "tokens_in": 0, "tokens_out": 0,
    }
    result = await critic_node(state)
    assert result["_critic_verdict"] == "PASS" and result["refined_query"] is None
