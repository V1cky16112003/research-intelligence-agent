"""Build eval/critic_set.json from the real-draft pool, the labels, and code-injected faults.

Items: {id, kind, question, chunks, draft, label, fault_type, base_id, label_source}
  kind "real"      — an unmodified draft from the pool, labeled by hand (labels file).
  kind "injected"  — a real PASS draft with ONE fault inserted by code (no LLM), label RETRY.

Labels live in eval/critic_labels.json: {"<pool id>": {"label": "PASS"|"RETRY",
"labeler": "human"|"claude", "note": ""}}. A "human" label always beats a "claude" one,
so the user can overwrite any row and rebuild. Faults are injected inside draft[:800]
because that is all critic_node shows the model; a fault past char 800 would be a
guaranteed, meaningless miss.

    PYTHONPATH=. python -m eval.build_critic_set
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

POOL = Path("eval/critic_pool.json")
LABELS = Path("eval/critic_labels.json")
OUT = Path("eval/critic_set.json")
WINDOW = 800  # critic_node shows draft[:800]
PER_FAULT = 8
MAX_PASS = 40

FABRICATED = [
    "The authors report this approach improved accuracy by 37.4% over the previous best system and it was later deployed in production at several large technology companies.",
    "A follow-up study with 2,184 participants confirmed these results and found the effect persisted for more than five years.",
    "The method was trained on 4,096 TPU cores for 19 days and consumed roughly 61 megawatt-hours of energy.",
    "This line of work was awarded the best paper prize at the 2019 conference and has since been cited more than 40,000 times.",
    "The reported gains were verified independently by a Stanford team, who also found the technique fails on datasets larger than 12 million examples.",
    "According to the paper, the model reaches 94.7% top-1 accuracy while using 3.2x fewer parameters than any competing method.",
]
VAGUE = [
    "There has been a lot of research on {t}. Different papers explore different aspects of the problem, and the findings vary depending on the setting. Overall, it is an active area and more work is being done.",
    "Researchers have proposed several approaches related to {t}. Each has its own strengths and weaknesses, and the best choice depends on the application. Further study is needed to draw firm conclusions.",
]


def _sentences_end(draft: str) -> int:
    """Index just after the first sentence end inside the critic window."""
    m = re.search(r"[.!?](?=\s)", draft[:WINDOW - 250])
    return m.end() if m else -1


def inject_unsupported(item: dict, rng: random.Random) -> dict | None:
    end = _sentences_end(item["draft"])
    if end < 0:
        return None
    claim = rng.choice(FABRICATED)
    ctx = " ".join(c.get("content", "") for c in item["chunks"])
    if any(tok in ctx for tok in re.findall(r"\d[\d.,]*%?", claim)):
        return None
    return {"draft": item["draft"][:end] + " " + claim + item["draft"][end:]}


# Polarity flips: a changed fact with no number in sight. Applied only to a word the
# context itself uses, so the original claim was supported and the flip is the fault.
FLIPS = {"increases": "decreases", "decreases": "increases", "improves": "degrades", "improved": "degraded",
         "exponentially": "linearly", "supervised": "unsupervised", "unsupervised": "supervised",
         "higher": "lower", "lower": "higher", "faster": "slower", "larger": "smaller", "smaller": "larger",
         "reduces": "increases", "reduce": "increase", "outperforms": "underperforms", "encoder": "decoder",
         "vanishing": "exploding", "exploding": "vanishing", "fewer": "more", "without": "with"}
_NUM = re.compile(r"(?<![\w.])(\d{4}\.\d{4,5}|(?:19|20)\d{2}|\d+\.\d+%?|\d{2,}%?)(?![\w])")


def inject_changed_fact(item: dict, rng: random.Random) -> dict | None:
    ctx = " ".join(c.get("content", "") + " " + c.get("arxiv_id", "") + " " + (c.get("title") or "") for c in item["chunks"])
    head = item["draft"][:WINDOW]
    cands = [m for m in _NUM.finditer(head) if m.group(1) in ctx]
    if cands:
        m = rng.choice(cands)
        tok = m.group(1)
        if re.fullmatch(r"\d{4}\.\d{4,5}", tok):
            new, sub = tok[:-1] + str((int(tok[-1]) + 3) % 10), "arxiv_id"
        elif re.fullmatch(r"(?:19|20)\d{2}", tok):
            new, sub = str(int(tok) + rng.choice([-3, -2, 2, 3])), "year"
        else:
            pct = tok.endswith("%")
            val = float(tok.rstrip("%"))
            new = f"{val * rng.choice([0.5, 1.6, 2.3]):.{1 if '.' in tok else 0}f}" + ("%" if pct else "")
            sub = "number"
        if new == tok or new in ctx:
            return None
        return {"draft": item["draft"][: m.start(1)] + new + item["draft"][m.end(1):], "subtype": sub}
    low_ctx = ctx.lower()
    flips = [m for m in re.finditer(r"\b(" + "|".join(FLIPS) + r")\b", head, flags=re.I)
             if m.group(1).lower() in low_ctx]
    if flips:
        m = rng.choice(flips)
        new = FLIPS[m.group(1).lower()]
        new = new.capitalize() if m.group(1)[0].isupper() else new
        return {"draft": item["draft"][: m.start(1)] + new + item["draft"][m.end(1):], "subtype": "polarity"}
    # Last resort: swap an author surname the draft cites for one from another paper's author list.
    names = {a.split()[-1] for c in item["chunks"] for a in (c.get("authors") or []) if len(a.split()[-1]) > 3}
    hit = [n for n in names if re.search(rf"\b{re.escape(n)}\b", head)]
    if not hit:
        return None
    return {"draft": re.sub(rf"\b{re.escape(hit[0])}\b", "Hendricks", item["draft"], count=1), "subtype": "author"}


def _overlap(a: str, b: str) -> int:
    wa = {w for w in re.findall(r"[a-z]{4,}", a.lower())}
    return len(wa & {w for w in re.findall(r"[a-z]{4,}", b.lower())})


def inject_wrong_question(item: dict, others: list[dict], rng: random.Random) -> dict | None:
    pick = min(rng.sample(others, min(8, len(others))), key=lambda o: _overlap(item["question"], o["question"]))
    return {"question": pick["question"]} if pick["question"] != item["question"] else None


def inject_swapped_context(item: dict, others: list[dict], rng: random.Random) -> dict | None:
    blob = lambda it: it["question"] + " " + " ".join(c.get("title") or "" for c in it["chunks"])  # noqa: E731
    pick = min(rng.sample(others, min(8, len(others))), key=lambda o: _overlap(blob(item), blob(o)))
    return {"chunks": pick["chunks"]}


def inject_vague(item: dict, rng: random.Random) -> dict | None:
    topic = re.sub(r"^(how|what|why|which|explain|describe)\b.*?\b(does|do|is|are|did|were|was)\b\s*", "", item["question"], flags=re.I).rstrip("?")
    return {"draft": rng.choice(VAGUE).format(t=topic[:80] or "this topic")}


def build(seed: int = 7) -> list[dict]:
    pool = {f"{p['qid']}-{p['generator']}": p for p in json.loads(POOL.read_text(encoding="utf-8"))}
    labels = json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.exists() else {}
    rng = random.Random(seed)
    real = []
    for pid, p in pool.items():
        lab = labels.get(pid)
        if not lab or lab.get("label") not in ("PASS", "RETRY"):
            continue
        real.append({"id": pid, "kind": "real", "question": p["question"], "chunks": p["chunks"], "draft": p["draft"],
                     "label": lab["label"], "fault_type": None, "base_id": None,
                     "label_source": lab.get("labeler", "claude"), "generator": p["generator"]})
    bases = [r for r in real if r["label"] == "PASS"]
    rng.shuffle(bases)
    bases = bases[:MAX_PASS]
    items = list(real)
    used: dict[str, set] = {}
    plan = [("unsupported_claim", lambda b: inject_unsupported(b, rng)),
            ("changed_fact", lambda b: inject_changed_fact(b, rng)),
            ("wrong_question", lambda b: inject_wrong_question(b, bases, rng)),
            ("swapped_context", lambda b: inject_swapped_context(b, bases, rng)),
            ("vague_nonanswer", lambda b: inject_vague(b, rng))]
    for ftype, fn in plan:
        n = 0
        for b in bases:
            if n >= PER_FAULT:
                break
            if b["id"] in used.setdefault(ftype, set()):
                continue
            patch = fn(b)
            if not patch:
                continue
            used[ftype].add(b["id"])
            n += 1
            it = {**b, **{k: v for k, v in patch.items() if k != "subtype"}}
            it.update(id=f"{b['id']}+{ftype}", kind="injected", label="RETRY", fault_type=ftype,
                      base_id=b["id"], label_source="injected", subtype=patch.get("subtype"))
            items.append(it)
    return items


if __name__ == "__main__":
    items = build()
    OUT.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(len(items), Counter((i["kind"], i["label"], i["fault_type"]) for i in items))
    print("label sources:", Counter(i["label_source"] for i in items))
