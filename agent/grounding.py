"""Deterministic grounding check used as the Critic (no LLM). Measured in docs/critic_eval.md.

RETRY when: a cited [n] exceeds the chunk count; a number is absent from the context; a sentence has
< SUPPORT of its content words in the context; or the draft shares < RELEVANCE of the question's content words.
"""
from __future__ import annotations

import re

SUPPORT, RELEVANCE = 0.45, 0.30
STOP = set("the a an of and or to in is are for with that this it as by on be from which can their its these those have has been such also more not into than then they them how what why does while using used use based about between".split())


def _words(t: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{4,}", t.lower()) if w not in STOP]


def check(question: str, draft: str, chunks: list[dict]) -> tuple[str, list[str]]:
    ctx = " ".join((c.get("content") or "") + " " + (c.get("title") or "") + " " + (c.get("arxiv_id") or "") for c in chunks)
    ctx_words, why = set(_words(ctx)), []
    cited = {int(n) for g in re.findall(r"\[([\d,\s]+)\]", draft) for n in re.findall(r"\d+", g)}
    if cited and max(cited) > len(chunks):
        why.append("citation")
    body = re.sub(r"\[[\d,\s]+\]", "", draft)
    if any(n not in ctx for n in re.findall(r"(?<![\w.])\d{2,}(?:\.\d+)?%?(?![\w])", body)):
        why.append("number")
    for s in re.split(r"(?<=[.!?])\s+", body):
        w = _words(s)
        if len(w) >= 6 and sum(x in ctx_words for x in w) / len(w) < SUPPORT:
            why.append("support")
            break
    qw = set(_words(question))
    if qw and len(qw & set(_words(draft))) / len(qw) < RELEVANCE:
        why.append("relevance")
    return ("RETRY" if why else "PASS"), why
