"""Measure the Critic offline: does it catch bad drafts without retrying good ones?

Runs `critic_node` (the production code path: same prompt, context rendering,
draft[:800] window, model pin) over eval/critic_set.json at temperature 0 and scores
the MODEL's raw verdict (`critic_raw_verdict`), not `_critic_verdict`, which the
empty/identical-refined_query collapse can turn from RETRY into PASS. SQL/graph/web
items are excluded by construction: critic_node skips them without an LLM call.

One command prints everything:
    PYTHONPATH=. python -m eval.run_critic            # run (resumable) then report
    PYTHONPATH=. python -m eval.run_critic --report   # report from the saved results

Design notes
- The gateway has no Redis: at temperature 0 the cache key repeats, so a cached
  re-run would report consistency 1.0 by construction.
- No NIM/Gemini tiers: a 429 must wait, not silently measure another model. Any
  result whose serving model is not the Critic pin is excluded and counted.
- Results stream to eval/critic_results.jsonl keyed (item id, run); a Groq daily
  token cap just stops the run, and the next invocation resumes.
- `--full-view --real-only --out <file>` is the truncation ablation (see docs/critic_eval.md).
- Consistency (3 runs) uses a stratified subset (--consistency-n) to fit the quota.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

TARGETS = {"recall": 0.80, "false_retry": 0.10, "kappa": 0.60, "consistency": 0.90}
TPM = 8000


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa for (label_a, label_b) pairs over {PASS, RETRY}."""
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in ("PASS", "RETRY"))
    return None if pe == 1 else (po - pe) / (1 - pe)


def _state(item: dict) -> dict:
    return {"user_query": item["question"], "draft_answer": item["draft"], "retrieved_chunks": item["chunks"],
            "sql_results": [], "retry_count": 0, "tokens_in": 0, "tokens_out": 0}


async def run(args) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    from agent.gateway import GatewayExhaustedError, LLMGateway
    from agent.nodes import critic_node
    from agent.registry import set_gateway

    gw = LLMGateway(groq_api_key=os.environ["GROQ_API_KEY"], gemini_api_key="unset", nvidia_api_key="",
                    redis_client=None, enable_gemini=False, critic_model=os.getenv("CRITIC_MODEL", ""))
    set_gateway(gw)
    import agent.nodes as _nodes

    _nodes.CRITIC_MODE = "llm"  # this eval measures the LLM Critic
    items = json.loads(Path(args.set).read_text(encoding="utf-8"))
    if args.real_only:
        items = [i for i in items if i["kind"] == "real"]
    if args.limit:
        items = items[: args.limit]
    if args.full_view:
        # Ablation: lift the production truncation (draft[:800], context 4000 chars) so the
        # report shows how much of the error is the Critic's keyhole view vs the model.
        import agent.nodes as nodes

        nodes.CRITIC_CONTEXT_CHARS = nodes.CRITIC_DRAFT_CHARS = 10**6
    out = Path(args.out)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["id"], r["run"]))
    rng = random.Random(1)
    sub = rng.sample(items, min(args.consistency_n, len(items)))
    jobs = [(it, 1) for it in items] + [(it, r) for r in (2, 3) for it in sub]
    pending = [(it, r) for it, r in jobs if (it["id"], r) not in done]
    print(f"{len(pending)} critic calls pending of {len(jobs)} (critic model {gw.critic_model})", flush=True)

    for it, r in pending:
        t0 = time.monotonic()
        for attempt in range(10):
            try:
                res = await critic_node(_state(it))
                break
            except GatewayExhaustedError as e:
                if "per day" in str(e).lower() or "tpd" in str(e).lower():
                    print("Daily token cap reached; results saved, rerun tomorrow to resume.", flush=True)
                    return
                await asyncio.sleep(25)
        else:
            print("Rate limited repeatedly; stopping so the run can be resumed.", flush=True)
            return
        call = res["llm_calls"][-1]
        row = {"id": it["id"], "run": r, "raw": res["critic_raw_verdict"], "final": res["_critic_verdict"],
               "status": res["critic_status"], "suppressed": res["critic_retry_suppressed"],
               "refined_query": res.get("refined_query"), "reason": res.get("critique"),
               "model": call.get("model"), "tokens": call.get("tokens_in", 0) + call.get("tokens_out", 0)}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Pace to the TPM cap: this call's tokens must "cost" tokens/TPM minutes.
        await asyncio.sleep(max(0.0, row["tokens"] / TPM * 60 - (time.monotonic() - t0)))


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def report(args) -> None:
    items = {i["id"]: i for i in json.loads(Path(args.set).read_text(encoding="utf-8"))}
    rows = [json.loads(line) for line in Path(args.out).read_text(encoding="utf-8").splitlines()] if Path(args.out).exists() else []
    pin = os.getenv("CRITIC_MODEL") or "openai/gpt-oss-20b"
    by_run: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_run[r["run"]][r["id"]] = r
    r1 = by_run.get(1, {})
    wrong_model = [i for i, r in r1.items() if r["model"] != pin]
    degraded = [i for i, r in r1.items() if r["status"] != "ok" and i not in wrong_model]
    scored = {i: r for i, r in r1.items() if i not in wrong_model}
    print(f"\n=== Critic eval: {len(scored)} items scored of {len(items)} ({len(r1)} run) ===")
    print(f"excluded: {len(wrong_model)} served by a model other than {pin}; "
          f"{len(degraded)} critic output unusable (empty/unparsable; counted as PASS, as at runtime)")
    # SQL/graph/web skip cases never reach this set (critic_node skips them with no LLM call).

    def pred(r):  # the model's own verdict; a degraded call is a runtime PASS
        return r["raw"] if r["status"] == "ok" else "PASS"

    cm = Counter((items[i]["label"], pred(r)) for i, r in scored.items())
    print("\nConfusion matrix (rows = true label, cols = Critic raw verdict), all items")
    print(f"{'':>8} {'PASS':>6} {'RETRY':>6}")
    for t in ("PASS", "RETRY"):
        print(f"{t:>8} {cm[(t, 'PASS')]:>6} {cm[(t, 'RETRY')]:>6}")

    def rate(sel, verdict):
        s = [i for i in scored if sel(items[i])]
        return (sum(pred(scored[i]) == verdict for i in s) / len(s) if s else None), len(s)

    rec_inj, n_inj = rate(lambda it: it["kind"] == "injected", "RETRY")
    rec_real, n_rr = rate(lambda it: it["kind"] == "real" and it["label"] == "RETRY", "RETRY")
    fr_real, n_pass = rate(lambda it: it["kind"] == "real" and it["label"] == "PASS", "RETRY")
    fr_final = (sum(scored[i]["final"] == "RETRY" for i in scored if items[i]["kind"] == "real" and items[i]["label"] == "PASS")
                / n_pass) if n_pass else None
    tp = sum(1 for i, r in scored.items() if items[i]["label"] == "RETRY" and pred(r) == "RETRY")
    fp = sum(1 for i, r in scored.items() if items[i]["label"] == "PASS" and pred(r) == "RETRY")
    prec = tp / (tp + fp) if tp + fp else None

    def flag(v, target, hi_good=True):
        if v is None:
            return "n/a"
        return "OK" if (v >= target if hi_good else v <= target) else "MISS"

    print("\nMetric                                   value   n    target   status")
    print(f"Catch rate, injected faults (recall)     {_pct(rec_inj)}  {n_inj:<4} >= {TARGETS['recall']}  {flag(rec_inj, TARGETS['recall'])}")
    print(f"Catch rate, real RETRY drafts (recall)   {_pct(rec_real)}  {n_rr:<4} >= {TARGETS['recall']}  {flag(rec_real, TARGETS['recall'])}")
    print(f"False-retry rate, real PASS (raw)        {_pct(fr_real)}  {n_pass:<4} <= {TARGETS['false_retry']}  {flag(fr_real, TARGETS['false_retry'], False)}")
    print(f"False-retry rate, real PASS (after collapse) {_pct(fr_final)}  {n_pass:<4}   (what users actually experience)")
    print(f"Precision of RETRY                       {_pct(prec)}")

    for src in ("human", "claude"):
        pairs = [(items[i]["label"], pred(r)) for i, r in scored.items()
                 if items[i]["kind"] == "real" and items[i].get("label_source") == src]
        k = kappa(pairs)
        note = "" if src == "human" else "  (labels by the assistant, NOT independent human labels)"
        print(f"Cohen's kappa vs {src:<6} labels, real drafts {_pct(k)}  {len(pairs):<4} >= {TARGETS['kappa']}  "
              f"{flag(k, TARGETS['kappa'])}{note}")

    print("\nCatch rate by fault type (injected, raw RETRY)")
    for ft in ("unsupported_claim", "changed_fact", "wrong_question", "swapped_context", "vague_nonanswer"):
        v, n = rate(lambda it, ft=ft: it.get("fault_type") == ft, "RETRY")
        print(f"  {ft:<18} {_pct(v)}  n={n}")
    sub = Counter()
    hit = Counter()
    for i, r in scored.items():
        st = items[i].get("subtype")
        if st:
            sub[st] += 1
            hit[st] += pred(r) == "RETRY"
    if sub:
        print("  changed_fact subtypes: " + ", ".join(f"{k} {hit[k]}/{sub[k]}" for k in sub))

    ids3 = [i for i in by_run.get(3, {}) if i in by_run.get(2, {}) and i in r1 and i not in wrong_model]
    if ids3:
        same = sum(len({pred(by_run[k][i]) for k in (1, 2, 3)}) == 1 for i in ids3)
        c = same / len(ids3)
        print(f"\nVerdict consistency over 3 runs: {_pct(c)} on {len(ids3)} items  >= {TARGETS['consistency']}  {flag(c, TARGETS['consistency'])}")
    else:
        print("\nVerdict consistency over 3 runs: n/a (runs 2-3 not finished)")

    sup = sum(r["suppressed"] for r in scored.values())
    raw_retry = sum(pred(r) == "RETRY" for r in scored.values())
    print(f"\nRETRY->PASS collapse (empty/identical refined_query): {sup}/{raw_retry} raw RETRYs")
    print(f"Tokens used this report: {sum(r['tokens'] for r in rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="eval/critic_set.json")
    ap.add_argument("--out", default="eval/critic_results.jsonl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--consistency-n", type=int, default=30)
    ap.add_argument("--report", action="store_true", help="only print the report")
    ap.add_argument("--full-view", action="store_true", help="ablation: no draft/context truncation")
    ap.add_argument("--real-only", action="store_true", help="skip injected faults")
    a = ap.parse_args()
    if not a.report:
        asyncio.run(run(a))
    report(a)
    sys.exit(0)
