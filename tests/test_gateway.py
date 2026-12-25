from __future__ import annotations

"""Unit tests for LLM gateway — no real API calls."""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai import RateLimitError

from agent.gateway import GatewayExhaustedError, LLMGateway


def _make_response(content: str = "hello", provider: str = "groq") -> dict:
    return {
        "content": content,
        "tool_calls": None,
        "tokens_in": 10,
        "tokens_out": 5,
    }


def _make_sdk_response(content: str = "hello", finish_reason: str = "stop") -> MagicMock:
    """Mimics the raw OpenAI SDK response object that _call_provider parses, as opposed
    to _make_response's already-normalized dict returned by _with_retry."""
    resp = MagicMock()
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.content = content
    choice.message.tool_calls = None
    resp.choices = [choice]
    resp.usage.prompt_tokens = 10
    resp.usage.completion_tokens = 5
    return resp


@pytest.mark.asyncio
async def test_groq_success():
    """Groq succeeds on first try — returns provider=groq, cached=False."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")
    gw._with_retry = AsyncMock(return_value=_make_response())
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert result["provider"] == "groq"
    assert result["cached"] is False
    assert result["content"] == "hello"


def test_construction_with_blank_nvidia_key():
    """nvidia_api_key defaults to '' and construction succeeds without it set."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="", gemini_api_key="fake")
    assert gw is not None


@pytest.mark.asyncio
async def test_groq_and_nim_429_falls_back_to_gemini():
    """Groq and NIM both rate-limited — gateway falls back to Gemini."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")

    call_order = []
    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        call_order.append(provider_name)
        if provider_name in ("groq", "nvidia_nim"):
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response("gemini answer")

    gw._with_retry = mock_retry
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert result["provider"] == "gemini"
    assert call_order == ["groq", "nvidia_nim", "gemini"]


@pytest.mark.asyncio
async def test_groq_429_falls_back_to_nim():
    """Groq rate-limited, NIM succeeds — gateway stops at NIM, never calls Gemini."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")

    call_order = []
    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        call_order.append(provider_name)
        if provider_name == "groq":
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response("nim answer")

    gw._with_retry = mock_retry
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert result["provider"] == "nvidia_nim"
    assert result["model"] == LLMGateway.NIM_MODEL
    assert call_order == ["groq", "nvidia_nim"]


@pytest.mark.asyncio
async def test_cache_hit():
    """Cache hit returns cached=True and skips LLM call entirely."""
    cached_payload = json.dumps({
        "content": "cached answer",
        "tool_calls": None,
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "tokens_in": 5,
        "tokens_out": 3,
    })
    mock_redis = MagicMock()
    mock_redis.get = AsyncMock(return_value=cached_payload)

    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake", redis_client=mock_redis)
    gw._with_retry = AsyncMock(side_effect=AssertionError("Should not call LLM on cache hit"))

    result = await gw.chat([{"role": "user", "content": "hi"}], cache=True)
    assert result["cached"] is True
    assert result["content"] == "cached answer"
    gw._with_retry.assert_not_called()


FALLBACK = "openai/gpt-oss-20b"  # second Groq tier is opt-in; the default chain no longer has one


@pytest.mark.asyncio
async def test_nim_model_override():
    """nim_model constructor override is used for the NIM fallback call and result."""
    gw = LLMGateway(
        groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake",
        nim_model="meta/llama-3.3-70b-instruct", groq_fallback_model=FALLBACK,
    )

    call_order = []
    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        call_order.append((provider_name, model))
        if provider_name == "groq":
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response("nim answer")

    gw._with_retry = mock_retry
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert result["provider"] == "nvidia_nim"
    assert result["model"] == "meta/llama-3.3-70b-instruct"
    assert call_order == [
        ("groq", LLMGateway.GROQ_MODEL),
        ("groq", FALLBACK),
        ("nvidia_nim", "meta/llama-3.3-70b-instruct"),
    ]


@pytest.mark.asyncio
async def test_gemini_disabled_raises_after_nim_exhausted():
    """enable_gemini=False must skip the Gemini tier entirely — never calling it."""
    gw = LLMGateway(
        groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake",
        enable_gemini=False,
    )

    call_order = []
    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        call_order.append(provider_name)
        raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})

    gw._with_retry = mock_retry
    with pytest.raises(GatewayExhaustedError):
        await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert call_order == ["groq", "nvidia_nim"]  # gemini never attempted


@pytest.mark.asyncio
async def test_all_three_exhausted():
    """Groq, NIM, and Gemini all fail — GatewayExhaustedError raised."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")

    async def always_fail(client, model, messages, temperature, max_tokens, tools, provider_name):
        raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})

    gw._with_retry = always_fail
    with pytest.raises(GatewayExhaustedError):
        await gw.chat([{"role": "user", "content": "hi"}], cache=False)


@pytest.mark.asyncio
async def test_with_retry_fails_fast_on_daily_quota_error():
    """A 'tokens per day' RateLimitError must not be retried — the quota can't clear
    within our [1s, 4s, 16s] backoff window, so retrying just wastes ~21s per call."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")

    daily_quota_error = RateLimitError(
        "Rate limit reached for model `llama-3.3-70b-versatile` in organization "
        "`org_fake` service tier `on_demand` on tokens per day (TPD): Limit 100000, "
        "Used 98963, Requested 1568. Please try again in 7m38.784s.",
        response=MagicMock(status_code=429),
        body={"message": "...", "type": "tokens", "code": "rate_limit_exceeded"},
    )

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=daily_quota_error)

    with pytest.raises(RateLimitError):
        await gw._with_retry(
            mock_client, "llama-3.3-70b-versatile",
            [{"role": "user", "content": "hi"}], 0.1, 512, None, "groq",
        )

    assert mock_client.chat.completions.create.call_count == 1  # no retries attempted


@pytest.mark.asyncio
async def test_redis_client_detection():
    """create_redis_client returns correct type based on URL scheme."""
    from agent.redis_client import LocalRedisClient, UpstashRedisClient, create_redis_client

    upstash = await create_redis_client("https://default:token@my-host.upstash.io")
    assert isinstance(upstash, UpstashRedisClient)

    local = await create_redis_client("redis://localhost:6379")
    assert isinstance(local, LocalRedisClient)

    none_client = await create_redis_client(None)
    assert none_client is None


def test_groq_model_is_not_a_decommissioned_llama():
    """Regression: Groq retired its Llama chat models, so `llama-3.3-70b-versatile`
    began returning 404 on every call. Because the gateway treats any Groq exception
    as "fall back", the primary tier failed silently 100% of the time and every
    request went to NVIDIA NIM's slow free-tier queue — mean latency 50s, p95 234s,
    and RAGAS CI timeouts. Nothing surfaced this as an error, so pin the expectation."""
    from agent.gateway import LLMGateway

    assert not LLMGateway.GROQ_MODEL.startswith("llama-")
    assert LLMGateway.GROQ_MODEL == "qwen/qwen3.8-27b"


@pytest.mark.asyncio
async def test_reasoning_effort_sent_only_to_gpt_oss_models():
    """gpt-oss needs reasoning_effort to stop hidden reasoning eating max_tokens, but
    NIM (meta/*) and Gemini reject the parameter — so it must be scoped by model."""
    from agent.gateway import LLMGateway

    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")
    seen: list[dict] = []

    async def fake_create(**kwargs):
        seen.append(kwargs)
        return _make_sdk_response("ok")

    gw._groq.chat.completions.create = fake_create
    await gw._call_provider(gw._groq, "openai/gpt-oss-120b", [], 0.0, 512, None)
    assert seen[-1]["reasoning_effort"] == "low"

    await gw._call_provider(gw._groq, "meta/llama-3.1-70b-instruct", [], 0.0, 512, None)
    assert "reasoning_effort" not in seen[-1]

    await gw._call_provider(gw._groq, "gemini-2.5-flash", [], 0.0, 512, None)
    assert "reasoning_effort" not in seen[-1]


@pytest.mark.asyncio
async def test_truncated_empty_generation_is_logged(caplog):
    """A reasoning model that burns max_tokens returns finish_reason=length with empty
    content and no exception. That silently broke the reranker on every query, so it
    must at least be visible in the logs rather than passing as a valid empty answer."""
    from agent.gateway import LLMGateway

    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")
    truncated = _make_sdk_response("", finish_reason="length")

    async def fake_create(**kwargs):
        return truncated

    gw._groq.chat.completions.create = fake_create
    with caplog.at_level("WARNING"):
        await gw._call_provider(gw._groq, "openai/gpt-oss-120b", [], 0.0, 128, None)

    assert "empty content" in caplog.text


@pytest.mark.asyncio
async def test_groq_model_override_is_used():
    """GROQ_MODEL/NIM_MODEL env overrides let a retired model be swapped by
    changing a Space secret instead of shipping code."""
    from agent.gateway import LLMGateway
    gw = LLMGateway(groq_api_key="k", gemini_api_key="k", groq_model="openai/gpt-oss-20b")
    gw._call_provider = AsyncMock(return_value={"content": "ok", "tokens_in": 1, "tokens_out": 1})
    await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert gw._call_provider.await_args.args[1] == "openai/gpt-oss-20b"


def test_settings_expose_model_overrides():
    from app.main import Settings
    s = Settings(_env_file=None, groq_model="a", nim_model="b")
    assert (s.groq_model, s.nim_model) == ("a", "b")


def _status_error(code: int):
    from openai import APIStatusError
    return APIStatusError(f"http {code}", response=MagicMock(status_code=code), body={})


@pytest.mark.asyncio
async def test_second_groq_model_answers_before_leaving_groq():
    """A 429 on the primary Groq model retries on the second Groq model (own token quota)
    and never touches NIM or Gemini."""
    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake", groq_fallback_model=FALLBACK)
    seen = []

    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        seen.append(model)
        if model == LLMGateway.GROQ_MODEL:
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response("fallback answer")

    gw._with_retry = mock_retry
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert (result["provider"], result["model"]) == ("groq", FALLBACK)
    assert seen == [LLMGateway.GROQ_MODEL, FALLBACK]


@pytest.mark.asyncio
async def test_second_groq_tier_can_be_disabled():
    gw = LLMGateway(groq_api_key="f", nvidia_api_key="f", gemini_api_key="f", groq_fallback_model="")
    seen = []

    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        seen.append(provider_name)
        if provider_name == "groq":
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response()

    gw._with_retry = mock_retry
    await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert seen == ["groq", "nvidia_nim"]


@pytest.mark.asyncio
async def test_circuit_opens_on_410_and_skips_dead_tier():
    """A retired model (410) is tried once, then skipped on later calls instead of
    costing a wasted request every time."""
    gw = LLMGateway(groq_api_key="f", nvidia_api_key="f", gemini_api_key="f")
    calls = []

    async def mock_retry(client, model, messages, temperature, max_tokens, tools, provider_name):
        calls.append(provider_name)
        if provider_name == "nvidia_nim":
            raise _status_error(410)
        if provider_name == "groq":
            raise RateLimitError("rate limited", response=MagicMock(status_code=429), body={})
        return _make_response()

    gw._with_retry = mock_retry
    msg = [{"role": "user", "content": "hi"}]
    await gw.chat(msg, cache=False)
    assert calls == ["groq", "nvidia_nim", "gemini"]
    calls.clear()
    await gw.chat(msg, cache=False)
    assert calls == ["groq", "gemini"]  # NIM skipped


@pytest.mark.asyncio
async def test_circuit_not_tripped_by_429_and_expires(monkeypatch):
    import agent.gateway as gwmod
    gw = LLMGateway(groq_api_key="f", nvidia_api_key="f", gemini_api_key="f")
    gw._trip_breaker("groq", "m", RateLimitError("x", response=MagicMock(status_code=429), body={}))
    assert gw._open_until == {}
    gw._trip_breaker("nvidia_nim", "m", _status_error(404))
    assert ("nvidia_nim", "m") in gw._open_until
    # expiry: past the deadline the tier is active again
    real = gwmod.time.monotonic()
    monkeypatch.setattr(gwmod.time, "monotonic", lambda: real + LLMGateway.BREAKER_GONE_SECONDS + 1)
    assert gw._open_until[("nvidia_nim", "m")] <= gwmod.time.monotonic()


@pytest.mark.asyncio
async def test_all_circuits_open_still_tries_every_tier():
    """Never fail without a call: if every breaker is open, ignore them."""
    gw = LLMGateway(groq_api_key="f", nvidia_api_key="f", gemini_api_key="f", groq_fallback_model=FALLBACK)
    for p, m in [("groq", LLMGateway.GROQ_MODEL), ("groq", FALLBACK),
                 ("nvidia_nim", LLMGateway.NIM_MODEL), ("gemini", LLMGateway.GEMINI_MODEL)]:
        gw._trip_breaker(p, m, _status_error(410))
    gw._with_retry = AsyncMock(return_value=_make_response("still works"))
    result = await gw.chat([{"role": "user", "content": "hi"}], cache=False)
    assert result["content"] == "still works"


def test_generation_chain_excludes_the_critic_model():
    """gpt-oss-20b is the Critic's alone: not a generation fallback by default."""
    gw = LLMGateway(groq_api_key="f", gemini_api_key="f")
    assert LLMGateway.GROQ_FALLBACK_MODEL == ""
    assert gw._groq_fallback_model == ""
    assert gw.critic_model == "openai/gpt-oss-20b"
    assert gw.critic_model != LLMGateway.GROQ_MODEL
    assert LLMGateway(groq_api_key="f", gemini_api_key="f", critic_model="x").critic_model == "x"


def test_provider_clients_have_bounded_timeouts():
    """A hung NIM connection once took 3 x 340s per call and ran out the RAGAS gate's clock."""
    gw = LLMGateway(groq_api_key="x", gemini_api_key="x", nvidia_api_key="x")
    for client in (gw._groq, gw._nim, gw._gemini):
        assert client.timeout == LLMGateway.REQUEST_TIMEOUT_SECONDS <= 60
    assert gw._nim.max_retries <= 1


def test_reporter_budget_fits_groq_output_limit():
    """Groq's free tier rejects a single request above 1000 output tokens per minute."""
    from agent import nodes

    assert nodes.REPORTER_MAX_TOKENS < 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason,cut_off", [("length", True), ("stop", False)])
async def test_cut_off_answer_is_flagged_to_the_user(finish_reason, cut_off):
    from agent import nodes, registry

    gw = LLMGateway(groq_api_key="fake", nvidia_api_key="fake", gemini_api_key="fake")
    gw._groq = MagicMock()
    gw._groq.chat.completions.create = AsyncMock(return_value=_make_sdk_response("partial", finish_reason))
    previous = registry._gateway
    registry.set_gateway(gw)
    try:
        out = await nodes.reporter_node({"user_query": "q", "retrieved_chunks": []})
    finally:
        registry.set_gateway(previous)
    assert out["draft_answer"] == "partial"
    assert out["final_report"] == "partial" + (nodes.TRUNCATED_NOTE if cut_off else "")
