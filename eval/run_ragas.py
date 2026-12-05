from __future__ import annotations

"""
RAGAS evaluation runner.

Runs the golden Q/A set through the RAG pipeline, scores with RAGAS,
logs to MLflow, and exits non-zero if thresholds are breached.

Usage:
    python -m eval.run_ragas [--golden eval/golden_set.json] [--fail-under-faithfulness 0.8]

CI usage (in GitHub Actions):
    python -m eval.run_ragas --ci
"""
import argparse
import asyncio
import json
import logging
import math
import os
import sys
import threading
import time
import types
from collections import deque
from pathlib import Path

# ragas 0.4.3 eagerly imports ChatVertexAI from langchain_community.chat_models.vertexai,
# which was removed in langchain-community >= 0.3.0. Stub the module with a dummy class
# so the import succeeds; ragas never instantiates it because we pass our own judge_llm.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    _vertexai_stub = types.ModuleType("langchain_community.chat_models.vertexai")
    _vertexai_stub.ChatVertexAI = type("ChatVertexAI", (), {})  # dummy — never instantiated
    sys.modules["langchain_community.chat_models.vertexai"] = _vertexai_stub

logger = logging.getLogger(__name__)

# Quality thresholds — CI fails if any metric drops below these
THRESHOLDS = {
    "faithfulness": 0.80,
    "answer_relevancy": 0.80,
    "context_precision": 0.80,
}


def _mean(val) -> float:
    """Average a RAGAS per-sample metric result, excluding NaN/None entries.

    ragas 0.4.3 returns a per-sample list/Series (not a scalar), and can
    return NaN for individual samples RAGAS couldn't score (e.g. empty
    context/answer). `v is not None` alone does not catch NaN — a NaN
    silently poisons the mean if included, which previously let a broken
    retrieval pipeline report a NaN "average" instead of a hard failure.
    """
    if hasattr(val, "mean"):
        val = list(val)
    vals = [v for v in val if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else float("nan")


class _SlidingWindowRateLimiter:
    """Thread-safe rate limiter: blocks until fewer than max_calls have been made
    in the trailing period_seconds window. RAGAS dispatches metric evaluations from
    a thread pool (not asyncio), so this uses threading.Lock, not an asyncio lock."""

    def __init__(self, max_calls: int, period_seconds: float) -> None:
        self._max_calls = max_calls
        self._period = period_seconds
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= self._period:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._max_calls:
                    self._timestamps.append(now)
                    return
                wait = self._period - (now - self._timestamps[0])
            if wait > 0:
                time.sleep(wait)


def _rate_limit_method(obj, method_name: str, limiter: "_SlidingWindowRateLimiter") -> None:
    """Monkey-patch a single bound method on `obj` to acquire `limiter` before calling through.

    Patches the method on the existing object rather than wrapping the object in a
    proxy — ragas's `instructor` integration does isinstance checks on the client,
    so substituting a duck-typed wrapper for the client itself would break that
    detection. Mutating the object's method in place preserves its type.
    """
    original = getattr(obj, method_name)

    def _rate_limited(*args, **kwargs):
        limiter.acquire()
        return original(*args, **kwargs)

    setattr(obj, method_name, _rate_limited)


class JudgeBudgetExceeded(RuntimeError):
    """The run has spent its judge token/request budget; stop instead of retrying into a 429."""


class _JudgeQuota:
    """Keeps judge traffic inside gpt-oss-120b's Groq limits: tokens per trailing minute
    (TPM) and a hard per-run cap on tokens and requests (the daily limits, TPD/RPD).

    Pre-call it reserves an estimate; post-call it swaps in the real `usage` so a
    chronic over- or under-estimate does not drift. Thread-safe (RAGAS uses threads).
    """

    def __init__(self, tpm: int, run_tokens: int, run_requests: int) -> None:
        self._tpm, self._run_tokens, self._run_requests = tpm, run_tokens, run_requests
        self._lock = threading.Lock()
        self._window: deque[list] = deque()  # [timestamp, tokens]
        self.tokens_used = 0
        self.requests_used = 0

    def acquire(self, est_tokens: int) -> list:
        while True:
            with self._lock:
                if self.tokens_used + est_tokens > self._run_tokens or self.requests_used >= self._run_requests:
                    raise JudgeBudgetExceeded(
                        f"judge budget spent ({self.tokens_used} tokens, {self.requests_used} requests)"
                    )
                now = time.monotonic()
                while self._window and now - self._window[0][0] >= 60.0:
                    self._window.popleft()
                in_window = sum(t for _, t in self._window)
                # `not self._window`: one call larger than the budget must still be able to run.
                if not self._window or in_window + est_tokens <= self._tpm:
                    entry = [now, est_tokens]
                    self._window.append(entry)
                    self.tokens_used += est_tokens
                    self.requests_used += 1
                    return entry
                wait = 60.0 - (now - self._window[0][0])
            time.sleep(max(wait, 0.05))

    def settle(self, entry: list, actual_tokens: int) -> None:
        with self._lock:
            self.tokens_used += actual_tokens - entry[1]
            entry[1] = actual_tokens


def _estimate_tokens(messages) -> int:
    chars = sum(len(str(m.get("content", ""))) for m in (messages or []))
    return chars // 3 + JUDGE_EST_OUTPUT_TOKENS  # ~3 chars/token is deliberately pessimistic


def _quota_limit_method(obj, method_name: str, quota: "_JudgeQuota") -> None:
    """Patch `obj.method_name` to reserve from `quota` first and settle with the real usage."""
    original = getattr(obj, method_name)

    def _limited(*args, **kwargs):
        entry = quota.acquire(_estimate_tokens(kwargs.get("messages")))
        resp = original(*args, **kwargs)
        total = getattr(getattr(resp, "usage", None), "total_tokens", None)
        if isinstance(total, int):
            quota.settle(entry, total)
        return resp

    setattr(obj, method_name, _limited)


# Headroom under each free-tier RPM cap for the LLMGateway calls that generate
# RAG answers during CI (Groq 30 RPM, NVIDIA NIM ~40 RPM free tier) — leaves
# room for the gateway's own retry/backoff traffic without tripping 429s.
GROQ_ANSWER_MAX_RPM = 25
NIM_ANSWER_MAX_RPM = 35

# The RAGAS judge runs on Groq too, but on a *different* model than answer
# generation (openai/gpt-oss-120b vs. LLMGateway.GROQ_MODEL, currently qwen3.8-27b,
# with gpt-oss-20b as its Groq fallback) — Groq tracks daily token quota per model,
# not per account, so judging keeps its own budget even when generation exhausts
# the others'. The 120b appears nowhere in the gateway chain, so it never grades
# its own answers.
GROQ_JUDGE_MAX_RPM = 20  # under Groq's 30 RPM free tier
GROQ_JUDGE_MAX_RETRIES = 6
JUDGE_MAX_WORKERS = 2
JUDGE_MAX_TOKENS = 2048

# openai/gpt-oss-120b free-tier limits on Groq: 30 RPM, 1K RPD, 8K TPM, 200K TPD.
# The RPM cap above was the only one enforced, but tokens are what bind: a 6-question
# CI run spends roughly 10 judge calls per question, and the 8K TPM / 200K TPD caps
# arrived first. The old default of --limit 20 projects past the daily cap, after
# which every call 429s, the SDK retries 6x, and ragas retried each job 10x more —
# the >30 min runs. These budgets stop *before* a cap, and fail fast when hit.
JUDGE_TPM_BUDGET = 7_000          # of 8K TPM (headroom for the estimate being off)
JUDGE_RUN_TOKEN_BUDGET = 150_000  # of 200K TPD (leaves room for a rerun the same day)
JUDGE_RUN_REQUEST_BUDGET = 500    # of 1K RPD
# Measured upper bound, not a guess: 6 questions finished in 8.4 min while TPM-bound
# (<= ~67K tokens), i.e. <= ~11K per question. Recalibrate from the usage line the
# run now logs.
JUDGE_TOKENS_PER_QUESTION = 12_000
MAX_JUDGE_QUESTIONS = JUDGE_RUN_TOKEN_BUDGET // JUDGE_TOKENS_PER_QUESTION
JUDGE_EST_OUTPUT_TOKENS = 600     # pre-call guess for the completion; replaced by real usage
RAGAS_JOB_MAX_RETRIES = 2         # ragas default is 10, on top of the SDK's own retries
RAGAS_JOB_TIMEOUT = 300

# answer_relevancy's embeddings. Gemini's OpenAI-compatible endpoint serves these;
# unlike the 5 RPM chat tier that ruled Gemini out as the *judge*, the embeddings
# tier is roomy, and answer_relevancy needs only a few vectors per question.
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_EMBED_MODEL = "gemini-embedding-001"
GEMINI_EMBED_MAX_RPM = 60


class _AsyncSlidingWindowRateLimiter:
    """Async sliding-window limiter for gateway calls issued from the CI event loop.

    Same trailing-window algorithm as `_SlidingWindowRateLimiter`, but async: the
    RAG-answer generation loop in `run_evaluation` awaits sequentially on a single
    event loop, so a blocking `time.sleep` would stall it — this awaits instead.
    """

    def __init__(self, max_calls: int, period_seconds: float) -> None:
        self._max_calls = max_calls
        self._period = period_seconds
        self._lock = asyncio.Lock()
        self._timestamps: deque[float] = deque()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and now - self._timestamps[0] >= self._period:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._max_calls:
                    self._timestamps.append(now)
                    return
                wait = self._period - (now - self._timestamps[0])
            if wait > 0:
                await asyncio.sleep(wait)


def _rate_limit_async_method(obj, method_name: str, limiter: "_AsyncSlidingWindowRateLimiter") -> None:
    """Monkey-patch a single async bound method on `obj` to acquire `limiter` before calling through."""
    original = getattr(obj, method_name)

    async def _rate_limited(*args, **kwargs):
        await limiter.acquire()
        return await original(*args, **kwargs)

    setattr(obj, method_name, _rate_limited)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RAGAS evaluation over golden set")
    p.add_argument("--golden", default="eval/golden_set.json", help="Path to golden set JSON")
    p.add_argument("--ci", action="store_true", help="CI mode: exit 1 if thresholds not met")
    p.add_argument("--limit", type=int, default=6, help=f"Max questions to evaluate (clamped to {MAX_JUDGE_QUESTIONS} to stay inside the judge's daily token limit)")
    p.add_argument("--judge-model", default="openai/gpt-oss-120b", help="LLM judge model for RAGAS, served by Groq (not NVIDIA NIM) — NIM's free-tier queue proved too slow/unreliable for CI. gpt-oss-120b is chosen for faithfulness (the strictest, claim-by-claim metric); it is deliberately a different Groq model from answer generation (LLMGateway.GROQ_MODEL), since Groq tracks daily token quota per model. Production no longer routes to it, so its quota is effectively dedicated to judging. 2026-12-02 spot check: it and gpt-oss-20b both scored 24/24 on easy fabricated-claim cases, so the 120b choice rests on headroom for subtle errors, not a measured gap.")
    p.add_argument("--mlflow-uri", default="", help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI env)")
    p.add_argument("--experiment-name", default="rag-quality-gate", help="MLflow experiment name")
    return p.parse_args(argv)


async def get_rag_answer(question: str, gateway) -> dict:
    """Run the RAG retrieval tool and get an LLM answer for a question."""
    from agent.tools import rag_retrieval_tool

    # Get retrieved chunks
    tool_result_json = await rag_retrieval_tool(question)
    tool_result = json.loads(tool_result_json)
    chunks = tool_result.get("results", [])

    # Build context from chunks
    context_texts = [c.get("content", "") for c in chunks[:5] if c.get("content")]

    if not context_texts:
        return {"answer": "No relevant context found.", "contexts": []}

    # Generate answer using gateway
    context_str = "\n\n".join(context_texts)
    messages = [
        {"role": "system", "content": "Answer the question based on the provided context. Be concise and accurate."},
        {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {question}"},
    ]
    resp = await gateway.chat(messages, temperature=0.1, max_tokens=512, cache=False)
    return {
        "answer": resp.get("content", ""),
        "contexts": context_texts,
    }


async def run_evaluation(args: argparse.Namespace) -> dict:
    """Run the full evaluation pipeline. Returns metrics dict."""
    from agent.gateway import LLMGateway
    from agent.redis_client import create_redis_client
    from db.connection import init_pool

    # Load golden set
    golden_path = Path(args.golden)
    if not golden_path.exists():
        logger.error("Golden set not found: %s", golden_path)
        sys.exit(1)

    limit = min(args.limit, MAX_JUDGE_QUESTIONS)
    if limit < args.limit:
        logger.warning(
            "--limit %d exceeds the judge's daily token budget; clamped to %d questions",
            args.limit, limit,
        )
    with open(golden_path) as f:
        golden_set = json.load(f)[:limit]

    logger.info("Loaded %d questions from golden set", len(golden_set))

    # Init DB + gateway
    db_url = os.getenv("DATABASE_URL", "")
    if db_url:
        await init_pool(db_url)

    redis_client = None
    redis_url = os.getenv("UPSTASH_REDIS_REST_URL", "")
    redis_token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "")
    if redis_url and redis_token and redis_url.startswith("https://"):
        from urllib.parse import urlparse
        parsed = urlparse(redis_url)
        combined = f"https://default:{redis_token}@{parsed.netloc}"
        redis_client = await create_redis_client(combined)
    else:
        logger.info("Upstash not configured — running without cache")

    gateway = LLMGateway(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        nvidia_api_key=os.getenv("NVIDIA_NIM_API_KEY", ""),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        redis_client=redis_client,
        # No nim_model override: this used to pin `meta/llama-3.3-70b-instruct`,
        # which NIM retired on 2026-08-26 and now answers 410 Gone. Because Gemini
        # is disabled below, that left the eval with a single working tier — when
        # Groq hit its daily token cap the whole fallback chain was dead and answer
        # generation failed outright, scoring 0.000 on every metric. Inheriting
        # LLMGateway.NIM_MODEL keeps this in step with the agent's own routing.
        enable_gemini=False,  # Gemini free tier (5 RPM) is too small for CI — disabled for now
    )
    # Proactively cap outbound RPM to each provider's free-tier ceiling (Groq 30,
    # NIM ~40) rather than relying solely on the gateway's reactive 429 backoff.
    _rate_limit_async_method(
        gateway._groq.chat.completions, "create",
        _AsyncSlidingWindowRateLimiter(GROQ_ANSWER_MAX_RPM, period_seconds=60.0),
    )
    _rate_limit_async_method(
        gateway._nim.chat.completions, "create",
        _AsyncSlidingWindowRateLimiter(NIM_ANSWER_MAX_RPM, period_seconds=60.0),
    )
    # rag_retrieval_tool fetches its gateway from the module-level registry
    # (not passed as an arg) — must register it before any retrieval runs,
    # or every call fails with "Gateway not initialized."
    from agent.registry import set_gateway
    set_gateway(gateway)

    # Collect answers + contexts
    logger.info("Running RAG pipeline on %d questions...", len(golden_set))
    questions, answers, contexts, ground_truths = [], [], [], []

    for item in golden_set:
        q = item["question"]
        logger.info("  Q: %s", q[:60])
        try:
            result = await get_rag_answer(q, gateway)
            questions.append(q)
            answers.append(result["answer"])
            contexts.append(result["contexts"] if result["contexts"] else ["no context retrieved"])
            ground_truths.append(item["ground_truth"])
        except Exception as e:
            logger.warning("Failed on question %s: %s", item["id"], e)
            questions.append(q)
            answers.append("Error: could not generate answer")
            contexts.append(["error"])
            ground_truths.append(item["ground_truth"])

    # Build RAGAS dataset
    try:
        from langchain_openai import OpenAIEmbeddings as LangchainOpenAIEmbeddings
        from openai import OpenAI
        from ragas import EvaluationDataset, SingleTurnSample
        from ragas import evaluate as ragas_evaluate
        from ragas.embeddings.base import LangchainEmbeddingsWrapper
        from ragas.llms import llm_factory

        # ragas.metrics gives pre-instantiated singletons (no () needed);
        # ragas.metrics.collections gives submodules which are not callable
        from ragas.metrics import answer_relevancy, context_precision, faithfulness

        samples = [
            SingleTurnSample(
                user_input=q,
                response=a,
                retrieved_contexts=c,
                reference=g,
            )
            for q, a, c, g in zip(questions, answers, contexts, ground_truths)
        ]
        dataset = EvaluationDataset(samples=samples)

        # Judge chat completions run on Groq, not NIM — NIM's free-tier queue proved
        # too slow/unreliable for CI (individual calls observed taking 30s-15min),
        # while Groq answered every generation call in this pipeline in under a
        # second. args.judge_model is deliberately a *different* Groq model than
        # anything in the generation chain, since Groq tracks daily token quota per
        # model — judging keeps its own independent budget.
        groq_judge_limiter = _SlidingWindowRateLimiter(GROQ_JUDGE_MAX_RPM, period_seconds=60.0)
        # max_retries: the SDK honours Groq's retry-after on 429. Its default of 2
        # gave up inside one TPM window and left a sample unscored (2026-10-08).
        groq_client = OpenAI(
            api_key=os.getenv("GROQ_API_KEY", ""),
            base_url="https://api.groq.com/openai/v1",
            max_retries=GROQ_JUDGE_MAX_RETRIES,
        )
        _rate_limit_method(groq_client.chat.completions, "create", groq_judge_limiter)
        judge_quota = _JudgeQuota(JUDGE_TPM_BUDGET, JUDGE_RUN_TOKEN_BUDGET, JUDGE_RUN_REQUEST_BUDGET)
        _quota_limit_method(groq_client.chat.completions, "create", judge_quota)
        # reasoning_effort="low" is load-bearing, not a tuning knob. gpt-oss emits
        # hidden reasoning before content, and under RAGAS's json_schema structured
        # output that reasoning can consume the whole generation, leaving Groq to
        # reject its own empty output with 400 json_validate_failed and
        # `failed_generation: ''`. instructor is configured for a single attempt, so
        # that surfaces as InstructorRetryException → faithfulness=NaN → the gate
        # fails. faithfulness is hit hardest because its NLI schema is the longest of
        # the three metrics. Verified against a real pipeline sample: default effort
        # raised json_validate_failed, "low" scored the sample cleanly.
        #
        # Do NOT "fix" this by raising max_tokens instead: Groq counts requested
        # max_tokens against this model's 8000 TPM limit, so max_tokens=8192 turns
        # the 400 into a 413 rate_limit_exceeded on every call.
        #
        # 2048 is the middle ground: RAGAS's default of 1024 truncates long
        # faithfulness statement lists (IncompleteOutputException — 2 of 3 samples
        # unscored on 2026-10-08), and with JUDGE_MAX_WORKERS=2 two in-flight
        # requests stay well under 8000 TPM.
        judge_llm = llm_factory(
            args.judge_model, client=groq_client, reasoning_effort="low",
            max_tokens=JUDGE_MAX_TOKENS,
        )

        # Embeddings go to Gemini. Groq has no embeddings endpoint, and NVIDIA NIM
        # — which served this until 2026-09 — retired its entire embeddings catalogue:
        # nv-embedqa-e5-v5, nv-embed-v1, llama-3.2-nv-embedqa-1b-v2 and bge-m3 all
        # answer 410 Gone. That surfaced as `answer_relevancy: nan` failing the CI
        # gate, which reads like a retrieval regression rather than a dead dependency,
        # so: any future embeddings 4xx should be checked against the provider's
        # model lifecycle page before anyone goes hunting in the retrieval code.
        # (`check_thresholds()` treats NaN as a hard failure — that is what caught it.)
        gemini_embed_limiter = _SlidingWindowRateLimiter(
            GEMINI_EMBED_MAX_RPM, period_seconds=60.0
        )

        # `ragas.embeddings.embedding_factory()`'s modern interface returns a class
        # that lacks `embed_query`, which the (deprecated but still-used) singleton
        # `answer_relevancy` metric requires — so build the legacy Langchain wrapper
        # directly instead. `check_embedding_ctx_length`/`tiktoken_enabled` stay off
        # because LangChain otherwise pre-tokenizes text into token-ID lists, which
        # this OpenAI-compatible endpoint rejects.
        gemini_embeddings = LangchainOpenAIEmbeddings(
            model=GEMINI_EMBED_MODEL,
            api_key=os.getenv("GEMINI_API_KEY", ""),
            base_url=GEMINI_OPENAI_BASE_URL,
            check_embedding_ctx_length=False,
            tiktoken_enabled=False,
        )
        _rate_limit_method(gemini_embeddings.client, "create", gemini_embed_limiter)
        judge_embeddings = LangchainEmbeddingsWrapper(gemini_embeddings)

        from ragas.run_config import RunConfig

        result = ragas_evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=judge_llm,
            embeddings=judge_embeddings,
            # RAGAS defaults to 16 concurrent jobs. The RPM limiter above caps
            # requests, not tokens, and 16 parallel ~1-3k-token judge calls
            # overrun Groq's 8000 TPM in seconds regardless of RPM.
            run_config=RunConfig(
                max_workers=JUDGE_MAX_WORKERS,
                max_retries=RAGAS_JOB_MAX_RETRIES,
                timeout=RAGAS_JOB_TIMEOUT,
            ),
        )
        logger.info(
            "Judge usage: %d tokens (budget %d), %d requests (budget %d)",
            judge_quota.tokens_used, JUDGE_RUN_TOKEN_BUDGET,
            judge_quota.requests_used, JUDGE_RUN_REQUEST_BUDGET,
        )

        metrics = {
            "faithfulness": _mean(result["faithfulness"]),
            "answer_relevancy": _mean(result["answer_relevancy"]),
            "context_precision": _mean(result["context_precision"]),
            "num_questions": len(questions),
        }
        for name in ("faithfulness", "answer_relevancy", "context_precision"):
            metrics[f"{name}_unscored"] = _unscored(result[name])

    except ImportError as e:
        logger.error("RAGAS import failed: %s", e)
        # Fallback: return placeholder metrics so CI doesn't crash on import issues
        metrics = {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "num_questions": len(questions),
            "error": str(e),
        }

    return metrics


def log_to_mlflow(metrics: dict, args: argparse.Namespace) -> None:
    """Log evaluation metrics to MLflow on DagsHub."""
    try:
        import mlflow

        tracking_uri = (
            args.mlflow_uri
            or os.getenv("MLFLOW_TRACKING_URI")
            or f"https://dagshub.com/{os.getenv('DAGSHUB_REPO', '')}.mlflow"
        )
        mlflow.set_tracking_uri(tracking_uri)

        # DagsHub auth. The username must be the token itself, not the literal
        # string "token" — DagsHub 401s on that and returns a misleading
        # "Set a password: .../user/settings/password" body, which reads like an
        # expired credential rather than a malformed one. Verified against the live
        # API: user=<token> and user=<dagshub-username> both return 200, user="token"
        # returns 401. Using the token for both fields also survives org-owned repos,
        # where the owner segment of DAGSHUB_REPO isn't the account that issued it.
        dagshub_token = os.getenv("DAGSHUB_TOKEN", "")
        if dagshub_token:
            os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_token
            os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token

        mlflow.set_experiment(args.experiment_name)
        with mlflow.start_run(run_name="ragas-ci-gate"):
            mlflow.log_params(
                {
                    "judge_model": args.judge_model,
                    "num_questions": metrics.get("num_questions", 0),
                    "faithfulness_threshold": THRESHOLDS["faithfulness"],
                    "answer_relevancy_threshold": THRESHOLDS["answer_relevancy"],
                    "context_precision_threshold": THRESHOLDS["context_precision"],
                }
            )
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
            logger.info("Metrics logged to MLflow: %s", tracking_uri)
    except Exception as e:
        logger.warning("MLflow logging failed (non-fatal): %s", e)


def _unscored(val) -> int:
    """Count samples the judge never scored (None/NaN) — see check_thresholds."""
    return sum(1 for v in list(val) if v is None or (isinstance(v, float) and math.isnan(v)))


def check_thresholds(metrics: dict) -> list[str]:
    """Return list of failed threshold messages, empty if all pass."""
    failures = []
    for metric, threshold in THRESHOLDS.items():
        value = metrics.get(metric, 0.0)
        # NaN comparisons are always False in Python (`nan < threshold` is
        # False), so a broken pipeline that produces NaN would otherwise
        # silently bypass the gate instead of failing it.
        if math.isnan(value) or value < threshold:
            failures.append(f"{metric}={value:.3f} < threshold={threshold}")
        # _mean drops unscored samples, so a judge that 429s on most of the set
        # still yields an "average" — of whichever samples survived. That read as
        # a faithfulness regression (0.424) when it was a quota outage. Fail it,
        # but say what it actually is.
        unscored = metrics.get(f"{metric}_unscored", 0)
        if unscored:
            failures.append(
                f"{metric}: judge errored on {unscored} sample(s) (likely provider "
                "rate limit) — score is from partial coverage, not a quality signal"
            )
    return failures


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    metrics = await run_evaluation(args)

    print("\n=== RAGAS Evaluation Results ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            threshold = THRESHOLDS.get(k)
            status = "pass" if threshold is None or v >= threshold else "FAIL"
            threshold_str = f" (threshold: {threshold})" if threshold else ""
            print(f"  [{status}] {k}: {v:.3f}{threshold_str}")
        else:
            print(f"  {k}: {v}")

    log_to_mlflow(metrics, args)

    if args.ci:
        failures = check_thresholds(metrics)
        if failures:
            print("\nRAGAS quality gate FAILED:")
            for f in failures:
                print(f"   {f}")
            sys.exit(1)
        else:
            print("\nRAGAS quality gate PASSED")
            sys.exit(0)


if __name__ == "__main__":
    asyncio.run(main())
