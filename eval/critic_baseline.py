"""Non-LLM Critic baseline: deterministic grounding checks, zero tokens.

Scored on the same eval/critic_set.json as the LLM Critic, but it sees the FULL draft
and all chunks (no keyhole), since it costs nothing. Flags RETRY when any rule fires:
  1. citation  — the draft cites [n] with n > number of chunks
  2. number    — a number/year in the draft appears nowhere in the context
  3. support   — a sentence has < SUPPORT of its content words in the context
  4. relevance — < RELEVANCE of the question's content words appear in the draft

    PYTHONPATH=. python -m eval.critic_baseline
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from agent.grounding import check


def main(path: str = "eval/critic_set.json") -> None:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    cm, by_fault = Counter(), {}
    for it in items:
        v, _ = check(it["question"], it["draft"], it["chunks"])
        cm[(it["label"], v)] += 1
        if it["kind"] == "injected":
            h = by_fault.setdefault(it["fault_type"], [0, 0])
            h[0] += v == "RETRY"
            h[1] += 1
    real = [(it["label"], check(it["question"], it["draft"], it["chunks"])[0]) for it in items if it["kind"] == "real"]
    rp = [v for lab, v in real if lab == "PASS"]
    rr = [v for lab, v in real if lab == "RETRY"]
    print("Non-LLM baseline (full draft + full context)")
    print(f"  confusion: PASS->{cm[('PASS','PASS')]}/{cm[('PASS','RETRY')]}  RETRY->{cm[('RETRY','PASS')]}/{cm[('RETRY','RETRY')]}  (pass,retry)")
    print(f"  false-retry on real PASS: {rp.count('RETRY')}/{len(rp)} = {rp.count('RETRY') / max(len(rp), 1):.3f}")
    print(f"  catch on real RETRY:      {rr.count('RETRY')}/{len(rr)} = {rr.count('RETRY') / max(len(rr), 1):.3f}")
    inj = sum(h[0] for h in by_fault.values()), sum(h[1] for h in by_fault.values())
    print(f"  catch on injected:        {inj[0]}/{inj[1]} = {inj[0] / max(inj[1], 1):.3f}")
    for k, (a, n) in by_fault.items():
        print(f"    {k:<18} {a}/{n}")


if __name__ == "__main__":
    main()
