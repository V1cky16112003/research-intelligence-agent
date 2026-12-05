# Critic accuracy: measured, 2026-12-05

**Decision (applied): the LLM Critic is replaced by a deterministic grounding check (`agent/grounding.py`, `CRITIC_MODE=deterministic`, now the default). The gpt-oss-20b Critic stays available with `CRITIC_MODE=llm` and is what `eval.run_critic` measures.**
The decision follows the rule set for this work ("replace it if the retry uplift is zero"). The measured
uplift is zero to slightly negative, and the Critic fails two other targets.
Read the caveats first: the real-draft labels were written by the assistant, not by an independent human, and
only 8 real drafts are labeled RETRY.

## What changed in the code

| Change | Where |
|---|---|
| Critic pinned to `openai/gpt-oss-20b` (`CRITIC_MODEL` env / `Settings.critic_model` / `LLMGateway.CRITIC_MODEL`); Planner, Executor, Reporter stay on `qwen/qwen3.8-27b` | `agent/gateway.py`, `agent/nodes.py`, `app/main.py` |
| `GROQ_FALLBACK_MODEL = ""`: gpt-oss-20b is no longer in the generation fallback chain (the second Groq tier is opt-in) | `agent/gateway.py` |
| `reasoning_effort="low"` (already applied to every gpt-oss call by the `GPT_OSS_PREFIX` guard); `max_tokens` 256 → 512 | `agent/gateway.py`, `agent/nodes.py` |
| **Empty-content bug fixed.** Empty output used to parse as `PASS` with no trace, which silently disabled the Critic. Now: one retry at `max_tokens=1024` without cache, then fail-open PASS with `critic_status` of `empty`, `unparsable` or `invalid` and a warning log | `critic_node`, `_parse_critic` |
| Runtime logging: every verdict logs `critic_verdict raw=… final=… status=… suppressed=… retry_count=… model=…`. Stored on state and on the trace span: `critic_raw_verdict` (model's own verdict), `critic_status`, `critic_retry_suppressed` (a RETRY collapsed to PASS because `refined_query` was empty or unchanged), plus the existing `agent.retry_count` | `agent/nodes.py`, `agent/state.py`, `agent/tracing.py` |
| Daily probe checks the Critic pin instead of the removed fallback pin | `scripts/probe_models.py` |
| `CRITIC_DRAFT_CHARS` constant (was a literal `800`) so the truncation can be ablated | `agent/nodes.py` |

## How the set was built

All of it is reproducible from this repo:

```
PYTHONPATH=. python -m eval.build_critic_pool        # real drafts: production executor + reporter on 72 questions
# label eval/critic_labels.json                      # {"<qid>-<generator>": {"label": "PASS|RETRY", "labeler": "human|claude"}}
PYTHONPATH=. python -m eval.build_critic_set         # -> eval/critic_set.json (real + code-injected faults)
PYTHONPATH=. python -m eval.run_critic               # confusion matrix + every metric below (resumable)
PYTHONPATH=. python -m eval.run_critic_uplift        # retry uplift (RAGAS faithfulness before/after)
PYTHONPATH=. python -m eval.critic_baseline          # non-LLM comparison, zero tokens
```

- **Real drafts (93 items total, 53 real).** The questions are the 26 golden ones, the 6 sentinel ones, and 40 more
  written for this run. Each was retrieved by the production `executor_node` and drafted by the production
  `reporter_node`. A second "lax" draft, written with a permissive prompt, was added for about a third of the
  questions, because a strict reporter rarely hallucinates and a pool without unfaithful drafts cannot test a Critic.
  Chunks are stored, not rendered strings, so the eval rebuilds the context through `_build_context` and
  `_critic_context` exactly as at runtime.
- **Labels: 45 PASS, 8 RETRY. `labeler` is `claude` on all 53.** The assistant read each draft (the first 800
  characters, which is what the Critic sees) against the visible context. A lax draft whose claims could not be
  checked in the visible context was left unlabeled (e.g. `q007-lax`, `q016-lax`, `q022-lax`, `q025-lax`, `x002-lax`,
  `x005-lax`, `x008-lax`, `x014-lax`, `x020-lax`). **These are not independent human labels.** The report prints
  kappa separately for `human` and `claude` labels. To finish the human calibration, set `labeler` to `"human"` on
  any row you re-label, rebuild the set, rerun, and the `human` kappa line fills in. A `human` label always overrides a
  `claude` one.
- **Injected faults (40 RETRY items, 8 each).** Code, not an LLM, applied to a PASS draft: an unsupported claim
  inserted after the first sentence, a changed fact (number, year, arXiv id, or a polarity flip such as
  exponentially→linearly), the question swapped for another topic's, the context swapped for another topic's, or the
  answer replaced with a vague non-answer. Every fault is placed inside the first 800 characters, because anything
  later is invisible to the Critic and would be a guaranteed, meaningless miss.
- **Measurement hygiene.** `critic_node` runs at temperature 0, no Redis (otherwise 3-run consistency would be 1.0
  by cache hit), and no NIM/Gemini tiers (a 429 waits instead of silently measuring another model). The *raw* model
  verdict is scored, not the post-collapse one. Every result records the serving model; none was served by anything
  but gpt-oss-20b. SQL/graph/web cases are excluded by construction (the node skips them with no LLM call).

## Results (gpt-oss-20b Critic, production prompt and truncation)

Confusion matrix, rows = true label, columns = Critic raw verdict, 93 items:

|  | PASS | RETRY |
|---|---|---|
| **PASS** (45 real) | 32 | 13 |
| **RETRY** (8 real + 40 injected) | 11 | 37 |

| Metric | Result | n | Target | Status |
|---|---|---|---|---|
| Catch rate, injected faults | 0.900 | 40 | ≥ 0.80 | met |
| Catch rate, **real** RETRY drafts | **0.125** (1 of 8) | 8 | ≥ 0.80 | **missed** |
| False-retry rate on good real drafts | **0.289** (13 of 45) | 45 | ≤ 0.10 | **missed** |
| Precision of RETRY | 0.740 | 50 flagged | n/a | n/a |
| Cohen's kappa vs `claude` labels | **−0.125** | 53 | ≥ 0.60 | **missed** (not human labels) |
| Cohen's kappa vs `human` labels | not measured | 0 | ≥ 0.60 | open |
| Verdict consistency, 3 runs | 1.000 | 30 | ≥ 0.90 | met |
| Faithfulness uplift after RETRY | **−0.041** | 12 | positive | **missed** |

Catch rate by injected fault type: unsupported claim 8/8, wrong question 8/8, swapped context 8/8, vague
non-answer 8/8, **changed fact 4/8** (polarity flips 4/7, arXiv-id change 0/1; the number and year faults found no
candidate in real drafts, which cite `[n]` and rarely give figures). The Critic is strong on the faults that I
injected and close to chance on the real ones. As predicted, injected faults were much easier than real ones.

Runtime-logging check: all 50 raw RETRYs carried a distinct, non-empty `refined_query`, so the empty/unchanged
collapse never fired (0 of 50). In production, every raw RETRY would have triggered a full re-retrieve,
re-draft and re-critique.

### Why the false retries happen (diagnosis, partly inferred)

- **The Critic's keyhole view.** It sees `draft[:800]` and a 4000-character context, but the reporter wrote up to
  400 words from 8 chunks. Of the 45 good drafts, 9 cite a chunk (`[7]`, `[8]`) that the Critic's truncated
  context does not show. **7 of those 9 were RETRYed (78%), against 6 of the other 36 (17%).** In 11 of the 13
  false retries the stated reason is a missing citation, an "incomplete" or "omitted" point, or vagueness, all of
  which is what a cut-off draft looks like. This attribution is from the reason text and citation indices, not from
  a controlled run. The controlled ablation (`--full-view --real-only`) is built and could not run: gpt-oss-20b has a
  **200,000 tokens/day cap**, and this run used 228k tokens before the ablation could start. Run it after the quota
  window frees.
- **The model validates unsupported claims from memory.** The Critic passed 7 of the 8 real RETRY drafts, mostly with reasons
  like "accurately describes self-attention (Q, K, V, softmax)". That is true in the world, but it is not in the
  context. Truncation does not explain this; it is the model judging plausibility instead of grounding.

### Retry uplift (real drafts only)

For the 14 real drafts with an actionable RETRY (13 false retries plus 1 true one), the production retry path
(executor retry branch, then reporter) was replayed and RAGAS faithfulness (judge `openai/gpt-oss-120b`) was
compared before and after. Injected drafts were not used: a retry there regenerates a clean answer, so the "uplift"
is guaranteed and meaningless.

12 pairs were scored (2 had a judge failure). Mean change **−0.041**; 1 improved, 3 got worse, 8 unchanged.
No retry was a no-op: all 14 found new chunks and re-drafted. The caveat that matters: the originals were already
faithful (before = 1.0 on 11 of 12), so there was almost nothing to gain, and the only genuine fault among them
(`q019-lax`) scored 1.0 before and after. A ceiling effect is why the mean is negative, and the sample is small.
What this does show is that a retry triggered by a false alarm costs time and tokens and can make a good answer
worse (`x009-strict` 1.0 → 0.79, `x004-strict` 1.0 → 0.86, `q012-strict` 1.0 → 0.83).

## Non-LLM comparison

`eval/critic_baseline.py` applies four deterministic rules (cited `[n]` beyond the chunk count, a number or year absent
from the context, a sentence with under 45% of its content words in the context, a draft that shares under 30% of the
question's content words). It sees the full draft and all chunks, since it is free. The thresholds were set a priori
and run once, not tuned.

| | LLM Critic | Non-LLM check |
|---|---|---|
| False-retry, real PASS | 0.289 | **0.067** (3/45) |
| Catch, real RETRY | 0.125 (1/8) | 0.375 (3/8) |
| Catch, injected | 0.900 | 0.825 |
| Changed-fact catch | 0.500 | 0.125 |
| Tokens per check | ~1.6k | 0 |

Read this one carefully too: the injected faults were built to be code-detectable, so the 0.825 flatters the
check, and 3/8 is a small count. Even so, on real drafts it is better on both axes and costs nothing.

## Decision

1. **Keep the pin work** (gpt-oss-20b out of the generation chain, Critic on its own model and quota, the
   empty-content fix, the verdict logging). It is strictly better instrumentation than before, and the daily probe covers it.
2. **Replace the LLM Critic with a deterministic grounding check** (`eval.critic_baseline.check` is the starting
   point), and send RETRY only when it fires. Reasons: uplift is not positive; false-retry is 2.9x the target; on real
   drafts it flags 1 of 8 true problems; and each wasted retry costs a re-retrieval (about 25 s on CPU in the eval),
   a reporter call and a Critic call. Applied: `critic_node` runs the check and makes no LLM call by default. The deterministic RETRY's refined query is just the question's own content words, so the benefit of its retries is **unmeasured**; rerun `eval.run_critic_uplift` against it before relying on retries. `CRITIC_MODE=llm` restores the old behavior.
3. If an LLM judge is wanted later for the faults the rules cannot see (an unsupported claim that reuses context words,
   a changed fact), fix the keyhole first (show the whole draft and all chunks) and re-measure with the ablation
   before trusting any model swap. Changing the model alone will not fix a truncated view.

## Caveats

- Real-draft labels are the assistant's. Human labels are the calibration this set still needs; kappa and the
  decision should be re-checked after at least the 8 RETRY rows and a sample of the 45 PASS rows are re-labeled.
- Only 8 real RETRY drafts exist, and 7 of them are lax-prompt drafts, so the real catch rate (1/8) has a wide interval.
  The 29% false-retry rate rests on 45 items and is the firmer number.
- The ablation, a larger real-RETRY set, and a human re-label are the next steps; the first needs the Groq 20b
  daily window to reset.
- Groq's free tier meters gpt-oss-20b at 8,000 tokens/minute and 200,000 tokens/day. A full run of this set (93
  items, plus 60 consistency calls) costs about 228k tokens, so it takes two days or a smaller consistency
  subset (`--consistency-n`). `run_critic` stops cleanly at the cap and resumes.
