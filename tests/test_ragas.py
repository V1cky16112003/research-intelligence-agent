from __future__ import annotations

"""Tests for the RAGAS evaluation runner."""
import json
import math
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from eval.run_ragas import (
    GROQ_ANSWER_MAX_RPM,
    GROQ_JUDGE_MAX_RPM,
    NIM_ANSWER_MAX_RPM,
    THRESHOLDS,
    _AsyncSlidingWindowRateLimiter,
    _mean,
    _rate_limit_async_method,
    _rate_limit_method,
    _SlidingWindowRateLimiter,
    check_thresholds,
    log_to_mlflow,
    parse_args,
)


def _golden():
    with open(Path("eval/golden_set.json"), encoding="utf-8") as f:
        return json.load(f)


def test_golden_set_is_20_items_half_single_half_multi_turn():
    data = _golden()
    assert len(data) == 20
    assert len({g["id"] for g in data}) == 20
    assert sum(g["type"] == "single" for g in data) == 10
    assert sum(g["type"] == "multi" for g in data) == 10
    for g in data:
        for key in ("turns", "standalone_question", "ground_truth", "reference", "reference_topics"):
            assert key in g, (g["id"], key)
        assert len(g["turns"]) == (1 if g["type"] == "single" else 2), g["id"]


def test_golden_set_prefixes_stay_balanced_for_limit_6_and_12():
    """--limit takes a prefix, so CI (6) and the free-tier run (12) must each mix both kinds."""
    data = _golden()
    for n in (6, 12):
        kinds = [g["type"] for g in data[:n]]
        assert kinds.count("single") == kinds.count("multi") == n // 2


def test_golden_set_reference_tools_exist_and_follow_ups_expect_no_new_tool():
    from agent.tools import TOOL_DISPATCH

    for g in _golden():
        for turn in g["turns"]:
            for call in turn["reference_tool_calls"]:
                assert call["name"] in TOOL_DISPATCH, (g["id"], call)
    # the pure follow-up kinds are the planner's empty-plan path
    assert all(g["turns"][-1]["reference_tool_calls"] == [] for g in _golden() if g["kind"] in ("followup", "graph_followup", "sql_followup"))


def test_stable_tool_calls_normalises_what_the_executor_runs():
    from eval.run_ragas import stable_tool_calls

    plan = [
        {"tool": "rag_retrieval", "args": {"query": "free text never matches"}},
        {"tool": "sql_analytics", "args": {"query_type": "total_papers", "year": 2020}},
        {"tool": "made_up_tool", "args": {"x": 1}},
    ]
    assert stable_tool_calls(plan) == [
        {"name": "rag_retrieval", "args": {}},
        {"name": "sql_analytics", "args": {"query_type": "corpus_stats"}},  # alias resolved, year dropped
        {"name": "rag_retrieval", "args": {}},  # unknown tool runs as rag_retrieval
    ]
    assert stable_tool_calls([]) == []


def test_contexts_from_update_renders_chunks_sql_and_graph_rows():
    from eval.run_ragas import EVAL_CONTEXTS, contexts_from_update

    update = {
        "retrieved_chunks": [{"title": f"P{i}", "content": f"abstract {i}"} for i in range(9)],
        "sql_results": [{"year": 2020, "paper_count": 7497}],
        "sql_summary": {"total_papers": 1},
        "aux_results": [{"tool": "graph_query", "summary": {}, "results": [{"coauthor": "X"}]}],
    }
    out = contexts_from_update(update)
    assert len(out) == EVAL_CONTEXTS + 2
    assert out[0].startswith("P0: abstract 0")
    assert out[EVAL_CONTEXTS].startswith("SQL:") and out[-1].startswith("graph_query:")
    assert contexts_from_update({"retrieved_chunks": [], "sql_results": [], "aux_results": []}) == []


def test_cache_key_changes_when_the_turns_change():
    from eval.run_ragas import _cache_key

    a = {"id": "g01", "turns": [{"user": "q"}]}
    assert _cache_key(a) == _cache_key(dict(a))
    assert _cache_key(a) != _cache_key({"id": "g01", "turns": [{"user": "other"}]})


def test_default_limit_is_12_and_is_the_free_tier_ceiling():
    from eval.run_ragas import MAX_JUDGE_QUESTIONS

    assert parse_args([]).limit == 12 == MAX_JUDGE_QUESTIONS


def test_check_thresholds_all_pass():
    """All metrics above threshold -> no failures."""
    metrics = {"faithfulness": 0.9, "answer_relevancy": 0.85, "context_precision": 0.8}
    failures = check_thresholds(metrics)
    assert failures == []


def test_check_thresholds_faithfulness_fails():
    """Faithfulness below threshold -> failure reported."""
    metrics = {"faithfulness": 0.5, "answer_relevancy": 0.85, "context_precision": 0.8}
    failures = check_thresholds(metrics)
    assert len(failures) == 1
    assert "faithfulness" in failures[0]


def test_check_thresholds_all_fail():
    """All metrics below threshold -> three failures."""
    metrics = {"faithfulness": 0.1, "answer_relevancy": 0.2, "context_precision": 0.3}
    failures = check_thresholds(metrics)
    assert len(failures) == 3


def test_thresholds_values():
    """Thresholds are set to the expected values."""
    assert THRESHOLDS["faithfulness"] == 0.80
    assert THRESHOLDS["answer_relevancy"] == 0.80
    assert THRESHOLDS["context_precision"] == 0.80


def test_check_thresholds_nan_is_a_failure():
    """A NaN metric must fail the gate, not silently pass it.

    `nan < threshold` is False in Python, so a naive `<` check alone would
    let a broken pipeline that produces NaN scores pass CI undetected.
    """
    metrics = {"faithfulness": float("nan"), "answer_relevancy": 0.85, "context_precision": 0.8}
    failures = check_thresholds(metrics)
    assert len(failures) == 1
    assert "faithfulness" in failures[0]


def test_mean_excludes_nan_and_none():
    """_mean must average only real values, ignoring NaN/None entries."""
    assert _mean([0.8, 0.9, float("nan"), None]) == pytest.approx(0.85)


def test_mean_all_nan_returns_nan():
    """_mean must return NaN (not 0.0) when every sample is unscoreable."""
    result = _mean([float("nan"), None])
    assert math.isnan(result)


def test_rate_limit_method_allows_calls_under_the_cap():
    """Calls within the per-minute cap must not be delayed."""
    mock_obj = MagicMock()
    original_create = mock_obj.create
    original_create.return_value = "response"
    limiter = _SlidingWindowRateLimiter(max_calls=5, period_seconds=60.0)

    _rate_limit_method(mock_obj, "create", limiter)

    start = time.monotonic()
    for _ in range(5):
        assert mock_obj.create() == "response"
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert original_create.call_count == 5


def test_rate_limit_method_shares_limiter_across_two_objects():
    """Two different objects patched with the same limiter share one call budget."""
    chat_obj = MagicMock()
    embed_obj = MagicMock()
    limiter = _SlidingWindowRateLimiter(max_calls=2, period_seconds=0.3)

    _rate_limit_method(chat_obj, "create", limiter)
    _rate_limit_method(embed_obj, "create", limiter)

    chat_obj.create()
    embed_obj.create()
    start = time.monotonic()
    chat_obj.create()  # 3rd call across both objects — must wait for the window
    elapsed = time.monotonic() - start

    assert elapsed >= 0.25


def test_rate_limit_blocks_once_cap_is_exceeded():
    """The (max_calls + 1)th call within the window must block until it clears."""
    # Short window so the test runs fast: 2 calls per 0.3s, instead of waiting 60s.
    limiter = _SlidingWindowRateLimiter(max_calls=2, period_seconds=0.3)
    limiter.acquire()
    limiter.acquire()
    start = time.monotonic()
    limiter.acquire()
    elapsed = time.monotonic() - start

    assert elapsed >= 0.25  # had to wait for the window to clear, not instant


def test_answer_rpm_caps_leave_headroom_under_free_tier():
    """Groq/NIM answer-generation caps stay under their published free-tier RPM."""
    assert GROQ_ANSWER_MAX_RPM == 25  # under Groq's 30 RPM free tier
    assert NIM_ANSWER_MAX_RPM == 35  # under NVIDIA NIM's ~40 RPM free tier


def test_judge_rpm_cap_leaves_headroom_under_free_tier():
    """Groq judge-model RPM cap stays under its published free-tier 30 RPM."""
    assert GROQ_JUDGE_MAX_RPM == 20


def test_judge_model_defaults_to_a_groq_model_with_a_separate_quota_bucket():
    """The RAGAS judge must default to a Groq model other than the answer-generation
    model — Groq tracks daily token quota per model, so a distinct judge model keeps
    judging alive even when generation exhausts its own quota, instead of the two
    competing for the same daily budget. Asserted against LLMGateway.GROQ_MODEL rather
    than a hardcoded name so that repointing generation (as when Groq decommissioned
    llama-3.3-70b-versatile) can never silently collapse the two onto one bucket."""
    from agent.gateway import LLMGateway

    args = parse_args([])
    assert args.judge_model == "openai/gpt-oss-120b"
    # Never a model in the generation chain — it would grade its own answers.
    assert args.judge_model not in (LLMGateway.GROQ_MODEL, LLMGateway.GROQ_FALLBACK_MODEL, LLMGateway.CRITIC_MODEL)


@pytest.mark.asyncio
async def test_async_rate_limit_allows_calls_under_the_cap():
    """Calls within the per-minute cap must not be delayed."""
    mock_obj = MagicMock()
    original_create = AsyncMock(return_value="response")
    mock_obj.create = original_create
    limiter = _AsyncSlidingWindowRateLimiter(max_calls=5, period_seconds=60.0)

    _rate_limit_async_method(mock_obj, "create", limiter)

    start = time.monotonic()
    for _ in range(5):
        assert await mock_obj.create() == "response"
    elapsed = time.monotonic() - start

    assert elapsed < 1.0
    assert original_create.call_count == 5


@pytest.mark.asyncio
async def test_async_rate_limit_blocks_once_cap_is_exceeded():
    """The (max_calls + 1)th call within the window must block until it clears."""
    # Short window so the test runs fast: 2 calls per 0.3s, instead of waiting 60s.
    limiter = _AsyncSlidingWindowRateLimiter(max_calls=2, period_seconds=0.3)
    await limiter.acquire()
    await limiter.acquire()
    start = time.monotonic()
    await limiter.acquire()
    elapsed = time.monotonic() - start

    assert elapsed >= 0.25  # had to wait for the window to clear, not instant


@pytest.mark.asyncio
async def test_async_rate_limit_enforces_cap_over_a_burst_of_calls():
    """A burst of calls well above the cap must never exceed max_calls in any trailing window."""
    limiter = _AsyncSlidingWindowRateLimiter(max_calls=3, period_seconds=0.3)
    call_times = []
    for _ in range(9):
        await limiter.acquire()
        call_times.append(time.monotonic())

    for i in range(len(call_times) - 3):
        window = call_times[i + 3] - call_times[i]
        assert window >= 0.29  # every 4th call must fall outside the prior window


def test_mlflow_auth_sends_the_token_as_the_username(monkeypatch):
    """DagsHub rejects the literal username "token" with 401 — verified against the live
    API, where user=<token> and user=<dagshub-username> both return 200. Sending the
    token as the username keeps auth working for org-owned repos too, where the owner
    segment of DAGSHUB_REPO is not the account that issued the token."""
    monkeypatch.setenv("DAGSHUB_TOKEN", "s3cret-token")
    monkeypatch.setenv("DAGSHUB_REPO", "someuser/somerepo")
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    fake_mlflow = MagicMock()
    monkeypatch.setitem(__import__("sys").modules, "mlflow", fake_mlflow)

    args = MagicMock()
    args.mlflow_uri = ""
    args.experiment_name = "test-exp"
    args.judge_model = "openai/gpt-oss-20b"
    log_to_mlflow({"faithfulness": 0.9, "num_questions": 3}, args)

    import os
    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "s3cret-token"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "s3cret-token"


def test_check_thresholds_fails_on_unscored_samples():
    """A judge 429 leaves samples unscored; averaging the survivors reported
    faithfulness=0.424 from a fraction of the set (2026-10-07). Partial coverage
    must fail as a judge error, distinct from a quality regression."""
    from eval.run_ragas import _unscored
    metrics = {"faithfulness": 0.9, "answer_relevancy": 0.9, "context_precision": 0.9,
               "faithfulness_unscored": _unscored([0.9, float("nan"), None])}
    failures = check_thresholds(metrics)
    assert len(failures) == 1
    assert "judge" in failures[0] and "2" in failures[0]


def test_check_thresholds_passes_with_full_coverage():
    metrics = {"faithfulness": 0.9, "answer_relevancy": 0.9, "context_precision": 0.9,
               "faithfulness_unscored": 0}
    assert check_thresholds(metrics) == []


def test_judge_concurrency_is_bounded():
    """16 concurrent judge calls overran Groq's 8000 TPM and left samples unscored."""
    from eval.run_ragas import GROQ_JUDGE_MAX_RETRIES, JUDGE_MAX_TOKENS, JUDGE_MAX_WORKERS
    assert JUDGE_MAX_WORKERS <= 2
    assert GROQ_JUDGE_MAX_RETRIES >= 4
    # 1024 truncated faithfulness output; 8192 trips the 8000 TPM cap per request
    assert 1024 < JUDGE_MAX_TOKENS * JUDGE_MAX_WORKERS < 8000


# --- judge quota (gpt-oss-120b: 8K TPM, 200K TPD, 1K RPD) ---------------------

def test_judge_quota_blocks_past_tpm_then_releases():
    from eval.run_ragas import _JudgeQuota

    q = _JudgeQuota(tpm=1000, run_tokens=10_000, run_requests=100)
    q.acquire(600)
    # Shrink the window so the test doesn't sleep 60s: age the first entry.
    q._window[0][0] -= 59.8
    start = time.monotonic()
    q.acquire(600)  # 600 + 600 > 1000 -> must wait for the first entry to age out
    assert 0.1 < time.monotonic() - start < 2.0


def test_judge_quota_stops_at_run_budget_instead_of_retrying():
    from eval.run_ragas import JudgeBudgetExceeded, _JudgeQuota

    q = _JudgeQuota(tpm=10_000, run_tokens=1000, run_requests=100)
    q.acquire(900)
    with pytest.raises(JudgeBudgetExceeded):
        q.acquire(200)


def test_judge_quota_stops_at_request_budget():
    from eval.run_ragas import JudgeBudgetExceeded, _JudgeQuota

    q = _JudgeQuota(tpm=10_000, run_tokens=100_000, run_requests=2)
    q.acquire(10)
    q.acquire(10)
    with pytest.raises(JudgeBudgetExceeded):
        q.acquire(10)


def test_judge_quota_settle_replaces_estimate_with_real_usage():
    from eval.run_ragas import _JudgeQuota

    q = _JudgeQuota(tpm=10_000, run_tokens=100_000, run_requests=100)
    entry = q.acquire(800)
    q.settle(entry, 300)
    assert q.tokens_used == 300


def test_default_limit_fits_daily_token_budget():
    from eval.run_ragas import (
        JUDGE_RUN_TOKEN_BUDGET,
        JUDGE_TOKENS_PER_QUESTION,
        MAX_JUDGE_QUESTIONS,
        parse_args,
    )

    assert parse_args([]).limit * JUDGE_TOKENS_PER_QUESTION <= JUDGE_RUN_TOKEN_BUDGET
    assert MAX_JUDGE_QUESTIONS * JUDGE_TOKENS_PER_QUESTION <= JUDGE_RUN_TOKEN_BUDGET <= 200_000
