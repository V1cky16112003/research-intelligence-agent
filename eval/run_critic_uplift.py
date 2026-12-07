"""Do the Critic's retries actually improve answers?

Takes REAL drafts (never injected ones: for those the retry regenerates from scratch
and uplift is guaranteed and meaningless) that the Critic RETRYs with a usable,
distinct refined_query, replays the production retry path (executor retry branch ->
reporter), and compares RAGAS faithfulness of the original vs the retried draft,
each against the context its own reporter saw. A retry that finds no new chunks is
counted as a no-op (the graph would END with the same draft) — uplift 0, reported
separately so it can't pad or hide the mean.

Needs eval/critic_results.jsonl from `python -m eval.run_critic`.
    PYTHONPATH=. python -m eval.run_critic_uplift
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import selectors
import statistics
from pathlib import Path

import eval.run_ragas  # noqa: E402,F401  stubs a langchain module that ragas imports and no longer ships

os.environ.setdefault("EMBED_DIM", "256")


def summarize(pairs: list[dict]) -> dict:
    """pairs: {before, after, noop}. Faithfulness is None when the judge failed."""
    scored = [p for p in pairs if p["before"] is not None and p["after"] is not None]
    deltas = [p["after"] - p["before"] for p in scored]
    real = [d for p, d in zip(scored, deltas) if not p["noop"]]
    return {
        "n_retries": len(pairs), "n_scored": len(scored), "n_noop": sum(p["noop"] for p in pairs),
        "mean_delta_all": statistics.fmean(deltas) if deltas else None,
        "mean_delta_new_evidence": statistics.fmean(real) if real else None,
        "n_improved": sum(d > 0 for d in deltas), "n_worse": sum(d < 0 for d in deltas),
    }


async def main(args) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    from openai import OpenAI
    from ragas import EvaluationDataset, SingleTurnSample
    from ragas import evaluate as ragas_evaluate
    from ragas.llms import llm_factory
    from ragas.metrics import faithfulness
    from ragas.run_config import RunConfig

    from agent.gateway import GatewayExhaustedError, LLMGateway
    from agent.nodes import executor_node, reporter_node
    from agent.registry import set_gateway
    from db.connection import init_pool
    from eval.run_ragas import (
        GROQ_JUDGE_MAX_RETRIES,
        GROQ_JUDGE_MAX_RPM,
        JUDGE_MAX_TOKENS,
        JUDGE_MAX_WORKERS,
        _mean,
        _rate_limit_method,
        _SlidingWindowRateLimiter,
    )

    items = {i["id"]: i for i in json.loads(Path(args.set).read_text(encoding="utf-8"))}
    rows = [json.loads(x) for x in Path(args.results).read_text(encoding="utf-8").splitlines()]
    todo = [r for r in rows if r["run"] == 1 and r["final"] == "RETRY" and r.get("refined_query")
            and items[r["id"]]["kind"] == "real"]
    print(f"{len(todo)} real drafts got an actionable RETRY", flush=True)
    if not todo:
        return

    await init_pool(os.environ["DATABASE_URL"])
    gw = LLMGateway(groq_api_key=os.environ["GROQ_API_KEY"], gemini_api_key="unset", nvidia_api_key="",
                    redis_client=None, enable_gemini=False)
    set_gateway(gw)

    redrafts = []
    for r in todo:
        it = items[r["id"]]
        st = {"user_query": it["question"], "retrieved_chunks": it["chunks"], "refined_query": r["refined_query"],
              "sql_results": [], "plan": [], "current_step": 0, "tools_called": [], "tokens_in": 0, "tokens_out": 0,
              "retry_count": 1}
        ex = await executor_node(st)
        st.update(ex)
        noop = bool(ex.get("_evidence_unchanged"))
        new_draft, new_chunks = it["draft"], ex["retrieved_chunks"]
        if not noop:
            for _ in range(10):
                try:
                    new_draft = (await reporter_node(st))["draft_answer"]
                    break
                except GatewayExhaustedError:
                    await asyncio.sleep(30)
        redrafts.append({"id": r["id"], "noop": noop, "draft": new_draft, "chunks": new_chunks,
                         "refined_query": r["refined_query"]})
        print(f"  retried {r['id']}: noop={noop}", flush=True)

    judge_client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",
                          max_retries=GROQ_JUDGE_MAX_RETRIES)
    _rate_limit_method(judge_client.chat.completions, "create", _SlidingWindowRateLimiter(GROQ_JUDGE_MAX_RPM, 60.0))
    judge = llm_factory(args.judge_model, client=judge_client, reasoning_effort="low", max_tokens=JUDGE_MAX_TOKENS)

    def sample(q, draft, chunks):
        return SingleTurnSample(user_input=q, response=draft,
                                retrieved_contexts=[c.get("content", "") for c in chunks[:8]] or ["no context"])

    samples = []
    for d in redrafts:
        it = items[d["id"]]
        samples += [sample(it["question"], it["draft"], it["chunks"]), sample(it["question"], d["draft"], d["chunks"])]
    res = ragas_evaluate(dataset=EvaluationDataset(samples=samples), metrics=[faithfulness], llm=judge,
                         run_config=RunConfig(max_workers=JUDGE_MAX_WORKERS))
    scores = list(res["faithfulness"])
    pairs = []
    for i, d in enumerate(redrafts):
        b, a = scores[2 * i], scores[2 * i + 1]
        clean = lambda v: None if v is None or v != v else float(v)  # noqa: E731
        pairs.append({"id": d["id"], "before": clean(b), "after": clean(a), "noop": d["noop"],
                      "refined_query": d["refined_query"]})
    Path(args.out).write_text(json.dumps({"pairs": pairs, "summary": summarize(pairs)}, indent=1), encoding="utf-8")
    print(json.dumps(summarize(pairs), indent=1))
    for p in pairs:
        print(f"  {p['id']:<28} before={p['before']} after={p['after']} noop={p['noop']}")
    print("mean faithfulness before/after:", _mean([p["before"] for p in pairs if p["before"] is not None]),
          _mean([p["after"] for p in pairs if p["after"] is not None]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval/critic_set.json")
    ap.add_argument("--results", default="eval/critic_results.jsonl")
    ap.add_argument("--out", default="eval/critic_uplift.json")
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    a = ap.parse_args()
    asyncio.run(main(a), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
