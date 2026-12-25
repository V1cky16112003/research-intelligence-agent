from __future__ import annotations

"""
LLM Gateway: Groq (primary) → second Groq model → NVIDIA NIM → Gemini, with a per-tier circuit breaker.

Features:
- Exponential backoff on 429/5xx: 4 total attempts with delays [1s, 4s, 16s] + ±20% jitter
- Falls back Groq → NVIDIA NIM → Gemini as each tier is exhausted
- Redis response cache (TTL 1hr, SHA256 key on model+messages+temperature+max_tokens+tools)
- Provider tagging on every response for audit logging
- OpenAI-format tool calling passed through unchanged to all three providers
- `nim_model` and `enable_gemini` are per-instance overrides — callers (e.g. the
  RAGAS CI gate) can pin a different NIM model or disable the Gemini tier
  without changing the defaults used by the production /chat path
"""
import asyncio
import hashlib
import json
import logging
import random
import time
from typing import Any

from openai import APIStatusError, AsyncOpenAI, RateLimitError

logger = logging.getLogger(__name__)


class GatewayExhaustedError(Exception):
    """Raised when all LLM providers fail after retries."""


# Published per-token pricing (USD per 1M tokens) for cost estimation. Groq/NIM
# free-tier usage on this project's account is actually $0, but modeling published
# rates makes cost visible now and stays correct if/when a paid tier is used —
# tracking "$0 forever" would hide the very routing signal this dashboard exists
# to surface. Unknown models fall back to (0.0, 0.0) rather than raising, so a new
# model showing up mid-cascade never breaks the chat path.
PRICING_PER_1M_TOKENS: dict[str, tuple[float, float]] = {
    # (prompt, completion) — Groq gpt-oss-120b published rate
    "openai/gpt-oss-120b": (0.15, 0.75),
    # NVIDIA NIM's current fallback model. Without an entry here the unknown-model
    # path would price every NIM call at $0 and quietly erase the routing signal the
    # dashboard exists to surface — exactly when calls are cascading off Groq.
    "openai/gpt-oss-20b": (0.10, 0.50),
    # Retired 2026-08-26 (410 Gone). Kept so historical llm_call_log rows still price.
    "meta/llama-3.1-70b-instruct": (0.35, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    # shortcut: no published rate checked for the 2026-12 pins (qwen/qwen3.8-27b,
    # nvidia/nemotron-3.5-bolt-e4b, gemini-3.5-flash-lite) — they price as $0 until
    # added here; fine on free tier, fix before relying on the cost dashboard.
}


def estimate_cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate $ cost for one call from published per-1M-token pricing."""
    price_in, price_out = PRICING_PER_1M_TOKENS.get(model, (0.0, 0.0))
    return (tokens_in / 1_000_000) * price_in + (tokens_out / 1_000_000) * price_out


class LLMGateway:
    """Routes LLM calls: Groq (primary) → NVIDIA NIM (fallback) → Gemini 2.5 Flash (fallback)."""

    # Groq decommissioned its Llama chat models: `llama-3.3-70b-versatile` now 404s
    # ("does not exist or you do not have access to it") on every request, so the
    # primary tier failed 100% of the time and every call silently cascaded to NVIDIA
    # NIM's slow free-tier queue — the cause of the 50s mean / 234s p95 latencies in
    # query_audit_log. 2026-12-02 free-tier benchmark (tool-call + grounded answer):
    # qwen3.8-27b was the fastest Groq model (~0.3s) and spent ~40 tokens on a planner
    # JSON call where gpt-oss-20b spent ~325 (hidden reasoning), so the 8000 TPM cap
    # stretches ~8x further. Checked: its `content` is clean JSON, no <think> blocks
    # (the old qwen3.6-27b problem). gpt-oss-120b/20b remain reachable as overrides.
    GROQ_MODEL = "qwen/qwen3.8-27b"
    # Optional second Groq tier (own token quota), OFF by default. gpt-oss-20b used
    # to sit here; it now belongs to the Critic alone (CRITIC_MODEL below) so the
    # Critic is a different family from the qwen generator and keeps its own quota.
    # Set groq_fallback_model to a model name to re-enable a second Groq tier.
    GROQ_FALLBACK_MODEL = ""
    # The Critic runs on a different model family than the Planner/Reporter (qwen),
    # so it never grades its own family's output. reasoning_effort="low" is applied
    # automatically by the GPT_OSS_PREFIX guard in _call_provider.
    CRITIC_MODEL = "openai/gpt-oss-20b"
    # Circuit breaker: HTTP statuses meaning the tier won't recover by retrying
    # (retired model, bad key) are skipped for 10 min; 5xx exhaustion for 30s.
    BREAKER_GONE_STATUSES = (401, 403, 404, 410)
    BREAKER_GONE_SECONDS = 600
    BREAKER_5XX_SECONDS = 30
    # NIM retired every gpt-oss and Llama chat model (410 Gone; gpt-oss-20b on
    # 2026-12-02). Of the five still-served chat models, nemotron-3.5-bolt-e4b is the
    # lightest: valid tool calls, ~0.9s answers, ~180 tokens/call vs ~600 for
    # nemotron-3.5-lightning. Swap via the NIM_MODEL secret if it too is retired.
    NIM_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

    # gpt-oss are reasoning models: they emit hidden reasoning tokens that are billed
    # against both `max_tokens` and Groq's 8000 TPM ceiling before any content appears.
    # At default effort a trivial reranking call burned 166 reasoning tokens; at "low"
    # it needs 79 and returns the same answer. None of this agent's Groq calls (plan
    # JSON, rerank ordering, report drafting, critic verdict) are deep-reasoning tasks,
    # so "low" buys latency and headroom at no measurable quality cost. Only Groq's
    # gpt-oss models accept this parameter — NIM (meta/*) and Gemini would 400 on it,
    # hence the prefix guard rather than sending it unconditionally.
    GPT_OSS_PREFIX = "openai/gpt-oss"
    REASONING_EFFORT = "low"
    # Pinned, not `gemini-flash-lite-latest`: an alias can change under us. 3.1-flash-lite
    # showed a 20s outlier in the benchmark and 2.5-flash-lite 404s.
    GEMINI_MODEL = "gemini-3.5-flash-lite"
    RETRY_DELAYS = [1.0, 4.0, 16.0]
    # The SDK default is 600s with 2 retries. On 2026-12-25 each NIM call hung
    # for 340s before a connection error, three times over, instead of failing over fast.
    REQUEST_TIMEOUT_SECONDS = 45.0
    NIM_MAX_RETRIES = 1

    def __init__(
        self,
        groq_api_key: str,
        gemini_api_key: str,
        nvidia_api_key: str = "",
        redis_client=None,
        nim_model: str = "",
        enable_gemini: bool = True,
        groq_model: str = "",
        groq_fallback_model: str | None = None,
        critic_model: str = "",
    ) -> None:
        self._groq = AsyncOpenAI(
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=self.REQUEST_TIMEOUT_SECONDS,
        )
        self._nim = AsyncOpenAI(
            api_key=nvidia_api_key or "unset",
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=self.REQUEST_TIMEOUT_SECONDS,
            max_retries=self.NIM_MAX_RETRIES,
        )
        self._gemini = AsyncOpenAI(
            api_key=gemini_api_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=self.REQUEST_TIMEOUT_SECONDS,
        )
        self._redis = redis_client
        self._nim_model = nim_model or self.NIM_MODEL
        self._groq_model = groq_model or self.GROQ_MODEL
        # None → class default; "" disables the second Groq tier.
        self._groq_fallback_model = self.GROQ_FALLBACK_MODEL if groq_fallback_model is None else groq_fallback_model
        self._enable_gemini = enable_gemini
        self.critic_model = critic_model or self.CRITIC_MODEL
        self._open_until: dict[tuple[str, str], float] = {}  # (provider, model) → monotonic deadline

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        tools: list[dict] | None = None,
        cache: bool = True,
        node: str = "unknown",
        is_retry: bool = False,
    ) -> dict[str, Any]:
        """
        Call the LLM with automatic 3-tier fallback.

        `node` and `is_retry` carry no routing logic — they're pass-through tags for
        cost/latency observability, letting the caller (a LangGraph node) attribute
        this call to itself and, if it's running because the Critic issued a RETRY,
        flag it so retry overhead can be reported separately from the happy path.

        Returns:
            {
                "content": str | None,
                "tool_calls": list | None,
                "provider": "groq" | "nvidia_nim" | "gemini",
                "model": str,
                "tokens_in": int,
                "tokens_out": int,
                "cost_usd": float,
                "latency_ms": int,
                "node": str,
                "is_retry": bool,
                "cached": bool,
            }
        Raises:
            GatewayExhaustedError: if Groq, NVIDIA NIM, and Gemini all fail.
        """
        start = time.monotonic()

        # Cache check
        model = model or self._groq_model
        cache_key = self._cache_key(model, messages, temperature, max_tokens, tools)
        if cache and self._redis:
            try:
                cached = await self._redis.get(cache_key)
                if cached:
                    result = json.loads(cached)
                    result["cached"] = True
                    result["node"] = node
                    result["is_retry"] = is_retry
                    result["cost_usd"] = 0.0  # served from cache — no provider call, no cost
                    result["latency_ms"] = int((time.monotonic() - start) * 1000)
                    return result
            except Exception:
                pass  # Cache miss on error — proceed

        # Tier order: Groq primary → second Groq model (its own token quota) → NIM → Gemini.
        tiers = [(self._groq, model, "groq")]
        if self._groq_fallback_model and self._groq_fallback_model != model:
            tiers.append((self._groq, self._groq_fallback_model, "groq"))
        tiers.append((self._nim, self._nim_model, "nvidia_nim"))
        if self._enable_gemini:
            tiers.append((self._gemini, self.GEMINI_MODEL, "gemini"))

        # Skip tiers whose breaker is open, but never all of them: with every breaker
        # open, trying everything beats failing without a single call.
        now = time.monotonic()
        active = [t for t in tiers if self._open_until.get((t[2], t[1]), 0.0) <= now] or tiers

        result = None
        failures: list[str] = []
        last_exc: Exception | None = None
        for client, tier_model, provider in active:
            try:
                result = await self._with_retry(
                    client, tier_model, messages, temperature, max_tokens, tools, provider
                )
            except Exception as exc:
                last_exc = exc
                failures.append(f"{provider}/{tier_model}: {exc}")
                self._trip_breaker(provider, tier_model, exc)
                logger.warning("%s/%s exhausted (%s), trying next tier", provider, tier_model, exc)
                continue
            result["provider"] = provider
            result["model"] = tier_model
            break
        else:
            raise GatewayExhaustedError(
                "All providers exhausted"
                + ("" if self._enable_gemini else " (Gemini fallback disabled)")
                + ". " + " | ".join(failures)
            ) from last_exc

        result["cached"] = False

        # Store in cache — before the node/is_retry/cost/latency tags are attached,
        # so a cache hit for the same prompt from a *different* node or retry state
        # doesn't replay stale attribution; those tags are filled in fresh above and
        # below on every call, hit or miss.
        if cache and self._redis:
            try:
                await self._redis.set(cache_key, json.dumps(result), ttl=3600)
            except Exception:
                pass  # Don't fail on cache write error

        result["node"] = node
        result["is_retry"] = is_retry
        result["cost_usd"] = estimate_cost_usd(result["model"], result["tokens_in"], result["tokens_out"])
        result["latency_ms"] = int((time.monotonic() - start) * 1000)

        return result

    def _trip_breaker(self, provider: str, model: str, exc: Exception) -> None:
        """Open the circuit for a tier that failed in a way that won't clear by retrying.

        Not tripped on 429: a throttled tier is healthy and recovers within the minute,
        and the next tier is tried immediately anyway. Without this, a retired model
        (410) cost one wasted call on every request until someone changed the pin.
        """
        status = getattr(exc, "status_code", None)
        if status in self.BREAKER_GONE_STATUSES:
            seconds = self.BREAKER_GONE_SECONDS
        elif isinstance(status, int) and status >= 500:
            seconds = self.BREAKER_5XX_SECONDS
        else:
            return
        self._open_until[(provider, model)] = time.monotonic() + seconds
        logger.warning("circuit open for %s/%s for %ds (HTTP %s)", provider, model, seconds, status)

    def _cache_key(
        self, model: str, messages: list, temperature: float, max_tokens: int, tools: list | None
    ) -> str:
        """SHA256-based cache key — includes max_tokens and tools to avoid collisions."""
        tools_hash = hashlib.sha256(
            json.dumps(tools or [], sort_keys=True).encode()
        ).hexdigest()[:16]
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "tools_hash": tools_hash,
            },
            sort_keys=True,
        )
        return "llm:" + hashlib.sha256(payload.encode()).hexdigest()[:32]

    async def _with_retry(
        self,
        client: AsyncOpenAI,
        model: str,
        messages: list,
        temperature: float,
        max_tokens: int,
        tools: list | None,
        provider_name: str,
    ) -> dict[str, Any]:
        """Call a provider with exponential backoff on 429/5xx.

        Makes up to len(RETRY_DELAYS)+1 total attempts. Delays [1s, 4s, 16s] ±20% jitter
        are applied between consecutive failed attempts, so all three delays are used.
        """
        last_exc: Exception | None = None
        max_attempts = len(self.RETRY_DELAYS) + 1
        for attempt in range(max_attempts):
            try:
                return await self._call_provider(client, model, messages, temperature, max_tokens, tools)
            except RateLimitError as exc:
                last_exc = exc
                # Any 429 fails over immediately, not just the daily-quota kind.
                # Groq's free tier caps at 8000 TPM, which a few concurrent /chat
                # requests blow straight through; sitting out the [1s, 4s, 16s]
                # backoff on a throttled provider while two healthy tiers idle cost
                # ~21s per LLM call, and an agent run makes six to ten of them. That
                # was the dominant term in an observed 486s p50 under 8-way load.
                break
            except APIStatusError as exc:
                if exc.status_code >= 500:
                    last_exc = exc
                else:
                    raise

            if attempt < len(self.RETRY_DELAYS):
                delay = self.RETRY_DELAYS[attempt]
                jitter = delay * random.uniform(-0.2, 0.2)
                wait = max(0.1, delay + jitter)
                logger.warning(
                    "%s error, retry %d/%d in %.1fs",
                    provider_name, attempt + 1, max_attempts - 1, wait,
                )
                await asyncio.sleep(wait)

        raise last_exc  # type: ignore[misc]

    async def _call_provider(
        self,
        client: AsyncOpenAI,
        model: str,
        messages: list,
        temperature: float,
        max_tokens: int,
        tools: list | None,
    ) -> dict[str, Any]:
        """Single provider call, returns normalized response dict (no provider/cached keys)."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
        if model.startswith(self.GPT_OSS_PREFIX):
            kwargs["reasoning_effort"] = self.REASONING_EFFORT

        resp = await client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        # gpt-oss models spend `max_tokens` on hidden reasoning before emitting any
        # content, so an under-budgeted call returns finish_reason="length" with
        # content="" and no error. Callers that json.loads() the content then fail
        # with "Expecting value: line 1 column 1 (char 0)" and silently degrade —
        # exactly how the reranker broke on every query without anyone noticing.
        # Log it loudly; a truncated generation is a bug, not a valid empty answer.
        if resp.choices[0].finish_reason == "length" and not (msg.content or "").strip():
            logger.warning(
                "%s returned empty content: reasoning consumed all %d max_tokens "
                "(finish_reason=length). Raise max_tokens for this call site.",
                model, max_tokens,
            )

        tool_calls = None
        if msg.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]

        return {
            "content": msg.content,
            "truncated": resp.choices[0].finish_reason == "length",
            "tool_calls": tool_calls,
            "tokens_in": resp.usage.prompt_tokens if resp.usage else 0,
            "tokens_out": resp.usage.completion_tokens if resp.usage else 0,
        }
