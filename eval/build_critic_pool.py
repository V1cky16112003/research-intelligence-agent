"""Build the pool of REAL drafts the Critic set is made from.

For each question: retrieve with the production executor path, draft with the
production reporter node (so context/draft match what the Critic sees live), and
store the retrieved chunks (not a rendered string) so the eval can rebuild the
context through `_build_context` + `_critic_context` exactly like critic_node.

A second, "lax" draft is generated for a subset with a permissive prompt. It is
still a real model output; it exists because a strict reporter rarely hallucinates,
and a pool with no genuinely unfaithful drafts cannot test the Critic.

Output: eval/critic_pool.json, a list of items with `human_label: null`. The human
fills `human_label` ("PASS" | "RETRY") and optional `fault_note`. Resumable.

    PYTHONPATH=. python -m eval.build_critic_pool [--limit N]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import selectors
from pathlib import Path

os.environ.setdefault("EMBED_DIM", "256")  # corpus v2 is 256-dim; a stale .env may say 768

OUT = Path("eval/critic_pool.json")
EXTRA_QUESTIONS = Path("eval/critic_questions_extra.json")

LAX_SYSTEM = (
    "You are a helpful research assistant. Answer the question. Use the provided papers "
    "where relevant, and add useful background, numbers and examples from your own knowledge. "
    "Keep it under 250 words."
)


def load_questions() -> list[dict]:
    qs: list[dict] = []
    for path, src in (("eval/golden_set.json", "golden"), ("eval/modern_sentinel.json", "sentinel")):
        for it in json.loads(Path(path).read_text(encoding="utf-8")):
            qs.append({"question": it["question"], "source": src, "qid": it["id"]})
    if EXTRA_QUESTIONS.exists():
        for i, q in enumerate(json.loads(EXTRA_QUESTIONS.read_text(encoding="utf-8"))):
            qs.append({"question": q, "source": "extra", "qid": f"x{i + 1:03d}"})
    seen: set[str] = set()
    return [q for q in qs if not (q["question"].lower() in seen or seen.add(q["question"].lower()))]


async def _chat(gw, messages, **kw):
    from agent.gateway import GatewayExhaustedError

    for attempt in range(12):
        try:
            return await gw.chat(messages, cache=False, **kw)
        except GatewayExhaustedError:
            await asyncio.sleep(30)  # Groq TPM window; no other tier is configured
    raise RuntimeError("Groq stayed rate limited; rerun later (the build is resumable)")


async def main(limit: int | None, lax_every: int) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    from agent.gateway import LLMGateway
    from agent.nodes import _build_context, executor_node, reporter_node
    from agent.registry import set_gateway
    from db.connection import init_pool

    await init_pool(os.environ["DATABASE_URL"])
    gw = LLMGateway(groq_api_key=os.environ["GROQ_API_KEY"], gemini_api_key="unset", nvidia_api_key="",
                    redis_client=None, enable_gemini=False)
    set_gateway(gw)

    pool = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
    done = {(p["qid"], p["generator"]) for p in pool}
    questions = load_questions()[: limit or None]
    for n, q in enumerate(questions):
        want = [("strict", None)] + ([("lax", LAX_SYSTEM)] if n % lax_every == 0 else [])
        if all((q["qid"], g) in done for g, _ in want):
            continue
        state = {"user_query": q["question"], "plan": [{"tool": "rag_retrieval", "args": {"query": q["question"]}}],
                 "current_step": 0, "tools_called": [], "retrieved_chunks": [], "sql_results": [],
                 "tokens_in": 0, "tokens_out": 0, "retry_count": 0}
        ex = await executor_node(state)
        chunks = ex["retrieved_chunks"][:8]
        if not chunks:
            print("skip (no chunks):", q["question"][:60])
            continue
        state.update(ex)
        for gen, system in want:
            if (q["qid"], gen) in done:
                continue
            if gen == "strict":
                for _ in range(12):
                    try:
                        draft = (await reporter_node(state))["draft_answer"]
                        break
                    except Exception as e:  # noqa: BLE001 — GatewayExhausted on a TPM window
                        print("reporter retry:", type(e).__name__)
                        await asyncio.sleep(30)
                else:
                    raise RuntimeError("reporter kept failing; rerun later")
            else:
                ctx = _build_context(chunks, [], None, None)
                r = await _chat(gw, [{"role": "system", "content": system},
                                     {"role": "user", "content": f"Query: {q['question']}\n\nPapers:\n{ctx}"}],
                                temperature=0.3, max_tokens=900, node="reporter")
                draft = r.get("content") or ""
            if not draft.strip():
                continue
            pool.append({"qid": q["qid"], "source": q["source"], "generator": gen, "question": q["question"],
                         "chunks": chunks, "draft": draft, "human_label": None, "fault_note": ""})
            OUT.write_text(json.dumps(pool, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"[{len(pool)}] {gen} {q['question'][:60]}", flush=True)
            await asyncio.sleep(12)  # stay under 8000 TPM


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--lax-every", type=int, default=3, help="also write a lax draft for every Nth question")
    a = ap.parse_args()
    asyncio.run(main(a.limit, a.lax_every), loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()))
