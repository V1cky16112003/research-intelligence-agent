# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Lint
ruff check . --ignore E501,E402

# Run all tests (no Docker required — conftest stubs heavy deps)
pytest tests/ -v --tb=short

# Run a single test file
pytest tests/test_agent.py -v

# Run RAGAS evaluation against live DB
python -m eval.run_ragas --ci --limit 6

# Corpus v2 reload (full runbook: docs/operations.md "Corpus reload")
PYTHONPATH=. python3 -m ingestion.fetch_citations --file <snapshot> --out data/citations.csv   # OpenAlex (default; keyless S2 throttles ~1k rows/15min), 2016-2024
DATABASE_URL="..." PYTHONPATH=. python3 -m ingestion.reset_corpus [--apply]                   # dry-run by default
DATABASE_URL="..." PYTHONPATH=. python3 -m db.apply_migration db/migrations/004_corpus_v2.sql

# Stage 1: Load ArXiv papers into Neon — most-cited per year 2016-2024, hash-sampled 2025+
DATABASE_URL="..." PYTHONPATH=. python3 -m ingestion.loader \
  --file /path/to/arxiv-metadata-oai-snapshot.json --categories cs.LG,cs.AI,cs.CL,cs.CV \
  --min-year 2016 --per-year 10000 --rank-file data/citations.csv --hash-from-year 2025

# Stage 2: Embed chunks — run on Kaggle/Colab GPU (see kaggle_ingestion.ipynb); CPU works for small deltas
DATABASE_URL="..." PYTHONPATH=. python3 -m ingestion.pipeline --limit 2000 --batch-size 100

# Nightly delta (what scheduled.yml runs): arXiv API -> hash sample -> upsert -> evict -> size check
DATABASE_URL="..." PYTHONPATH=. python3 -m ingestion.fetch_recent --hours 30 --budget 100000

# Apply hybrid search schema migration (tsvector + GIN index for BM25)
psql $DATABASE_URL -f db/migrations/001_contextual_retrieval.sql

# Apply the LLM cost/latency observability migration (llm_call_log table + views)
psql $DATABASE_URL -f db/migrations/002_llm_call_log.sql

# Shrink embeddings from fp32 to fp16 — the fix for the Neon 512 MB ceiling.
# Takes an ACCESS EXCLUSIVE lock on chunks for ~1 min; see docs/storage.md.
psql $DATABASE_URL -f db/migrations/003_halfvec_embeddings.sql

# ...or apply any migration without a local psql client (uses the app's psycopg):
PYTHONPATH=. python3 -m db.apply_migration db/migrations/003_halfvec_embeddings.sql --dry-run
DATABASE_URL="..." PYTHONPATH=. python3 -m db.apply_migration db/migrations/003_halfvec_embeddings.sql

# Repair published_at on already-loaded papers (dry-run by default; --apply to write).
# The original loader wrote `update_date` into `published_at`; see docs below.
PYTHONPATH=. python3 -m ingestion.backfill_dates \
  --file dataset/arxiv-metadata-oai-snapshot.json --apply

# Sync papers (authors, categories) into the Neo4j knowledge graph
NEO4J_URI="..." NEO4J_USER="..." NEO4J_PASSWORD="..." DATABASE_URL="..." PYTHONPATH=. python3 -m graph.graph_sync --limit 10000

# Local dev with Docker
docker-compose up --build
```

## Architecture

The app is a FastAPI service (port 7860) deployed on Hugging Face Spaces (Docker) with a React frontend on Vercel.

**Request flow:** React UI → `POST /chat` → `run_agent()` → LangGraph graph → tool calls → Neon Postgres / DuckDuckGo → audit log write.

### LangGraph Agent (`agent/`)

Four-node state machine: **Planner → Executor → Critic → Reporter**

- `state.py` — `AgentState` TypedDict; the graph's shared state schema. `retrieved_chunks` and `sql_results` carry the RAG and SQL tool output; `aux_results` (`[{tool, summary, results}]`) carries everything else. That field exists because `graph_query` and `web_search` were previously *write-only*: the executor logged them to `tool_results` for audit, then returned a state update naming only chunks and SQL rows, so `_build_context` never saw them and the reporter answered "the provided context does not contain any information" on a tool call that had in fact succeeded. Any new tool that returns neither chunks nor SQL rows must route into `aux_results`, which `_build_context` renders (capped at `MAX_AUX_ROWS = 25`) for both the reporter and the critic
- `nodes.py` — one async function per node; gateway is fetched from the module-level registry (not stored in state)
- `registry.py` — module-level singleton (`set_gateway` / `get_gateway`); avoids LangGraph stripping non-schema state keys
- `graph.py` — wires the graph, `init_graph()` sets up `AsyncPostgresSaver` at startup, falls back to in-memory if no DB
- `tools.py` — `TOOL_DISPATCH` dict mapping tool name → async function: `rag_retrieval`, `sql_analytics`, `web_search`, `graph_query`. `sql_analytics_tool` dispatches on `query_type` — one of `corpus_stats`, `papers_by_category`, `papers_by_year`, `papers_by_month`, `top_authors`, `query_volume`, `provider_latency`, `experiments`, `cost_by_node`, `retry_overhead` — plus a `_QUERY_TYPE_ALIASES` map that absorbs the planner's near-misses (`total_papers` → `corpus_stats`). Aggregate questions ("how many papers?") route to `corpus_stats`, which returns one row. `rag_retrieval_tool` runs hybrid search (vector + BM25 RRF, `candidate_multiplier=6` since 2026-12-06 — widened while chasing the PR #13 RAGAS `context_precision` 0.655 < 0.80 failure; foundational originals such as DPO/Mamba/self-consistency still miss the top 8, unfixed) and returns the top 8 by RRF rank — the LLM rerank was removed 2026-12-02 (a serial call + ~1.1k tokens per question; RAGAS not yet re-run to confirm no precision loss). `planner_node` skips its LLM call for plain semantic questions (`_is_plain_search`: no tool-hint keywords, not a follow-up) and plans a single `rag_retrieval` step; a retry puts newly found chunks first so they land inside the 8 the reporter sees (`MAX_CONTEXT_CHUNKS`). `graph_query_tool` answers relational questions (co-authorship, shared subfields) via fixed parameterized Cypher templates against Neo4j — never LLM-generated Cypher — and falls back to equivalent Postgres queries when Neo4j is unset, unreachable, or returns nothing (see Knowledge Graph below).
- `gateway.py` — `LLMGateway`: Groq (`qwen/qwen3.8-27b`) → optional second Groq model (`groq_fallback_model`, **off by default**: `openai/gpt-oss-20b` was moved out of the chain 2026-12-05 and belongs to the Critic alone) → NVIDIA NIM (`nvidia/nemotron-3.5-bolt-e4b`) → Gemini (`gemini-3.5-flash-lite`), cascading fallback (all lightweight, chosen 2026-12-02 for free-tier latency/token cost). A per-tier circuit breaker (`_open_until`, in-process) skips a tier for 10 min after 401/403/404/410 and 30s after 5xx exhaustion, never on 429, and is ignored if it would leave no tier; wraps Upstash Redis cache. A 429 from any tier fails over *immediately* rather than serving the `[1s, 4s, 16s]` backoff — that backoff is reserved for 5xx. Groq's free tier caps at 8000 TPM, which a handful of concurrent `/chat` requests exceed; waiting it out cost ~21s per LLM call across the six-to-ten calls an agent run makes, and was the dominant term in an observed 486s p50 under 8-way concurrency. NIM's `meta/llama-3.1-70b-instruct` was retired 2026-08-26 and answers 410 Gone; a live probe of NIM's 82 advertised models found nearly all 404/410 on the free tier, leaving `openai/gpt-oss-20b` as the one servable chat model — until 2026-12-02, when that pin also returned 410 (red CI: that plus a paused Supabase's DNS outage). A re-probe then found five other NIM chat models returning valid tool calls; a Groq/NIM/Gemini benchmark (Groq 403s there were a missing User-Agent) picked the current lightweight pins above. Not yet measured: RAGAS quality with the new pins, daily token limits, behaviour under concurrency; the 2026-12 pins have no entry in `PRICING_PER_1M_TOKENS` so they price as $0
- `redis_client.py` — thin Upstash REST client (no persistent TCP connection); `incr_window` backs the API rate limiter via one `/pipeline` call (`INCR` + `EXPIRE NX`)
- `tracing.py` — OpenTelemetry: `run_span` (root, one per run) + `traced_node` (wraps each node in `build_graph`). The root is carried in a ContextVar, not attached, because `stream_agent` is an async generator and attach/detach across a `yield` raises; LangGraph copies context into node tasks so parenting still holds (`tests/test_tracing.py` checks this through a real `StateGraph`). Export only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set

By default the Critic is deterministic (`CRITIC_MODE=deterministic`, `agent/grounding.py`, no LLM call; replaced the LLM Critic 2026-12-05 per `docs/critic_eval.md`). With `CRITIC_MODE=llm` it runs on `LLMGateway.CRITIC_MODEL` (`openai/gpt-oss-20b`, override with `CRITIC_MODEL`) so it is a different family from the qwen generator; an empty/unparsable reply is retried once at a larger `max_tokens`, then fails open to PASS with `critic_status` ≠ `ok` (logged as a warning, a `critic_verdict …` info line per verdict, and span attributes `agent.critic_raw_verdict/critic_status/critic_retry_suppressed`). Measured accuracy: `docs/critic_eval.md` (`python -m eval.run_critic`). The Critic node returns `RETRY` or `PASS`; the graph loops back to Executor up to `MAX_RETRIES = 3` times before forcing Reporter. The critic (both modes) also PASSes when the planner chose an explicit empty plan (`plan == []`, e.g. "Summarize that" follow-ups) — retrying re-retrieved on the literal follow-up text and pushed junk chunks to the top. Two short-circuits keep that loop from spending LLM time it cannot use: the critic PASSes without an LLM call when the context holds SQL or `aux_results` (a retry only re-runs `rag_retrieval`, which can't improve a structured answer), and the executor sets `_evidence_unchanged` when a retry's chunks are all duplicates, routing straight to END with the existing draft. Before this, warm SQL/graph questions took 85–112s live — three wasted reporter+critic round trips each.

### API (`app/main.py`)

`Settings` (pydantic-settings) reads from `.env`. Redis URL is assembled at runtime from either `REDIS_URL` or `UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN`. `/chat` and `/chat/stream` are rate-limited per IP (`CHAT_RATE_LIMIT_PER_MINUTE`, default 20 → `429`; counted in Redis via `incr_window`, in-process fallback) and admission-controlled (`MAX_CONCURRENT_CHATS`, default 4 → `503` + `Retry-After`, because past ~4 concurrent runs Groq's free 8000 TPM just turns extra requests into 429 queueing), with a CORS allowlist (`ALLOWED_ORIGINS`); see `docs/security.md`. Rejections happen before an SSE stream opens so clients see a real status code. Every response carries `X-Request-ID`, which is stamped on every log line (`LOG_FORMAT=json` by default). **Auth:** setting `SUPABASE_URL` makes `/chat` and `/chat/stream` require a Supabase access token (`app/auth.py`: JWKS or legacy `SUPABASE_JWT_SECRET`; rejects `alg:none` and anonymous sessions); the verified user ID then keys the rate limit, a per-user daily cap (`USER_DAILY_QUERY_LIMIT`), and namespaces `session_id` as `<user_id>:<uuid>` so one user can't load another's checkpointed history. The frontend gates on `VITE_SUPABASE_URL`/`VITE_SUPABASE_ANON_KEY` (`AuthGate.jsx`, GitHub OAuth + email magic link — Supabase's built-in mailer only sends ~2 emails/hour, so OAuth is primary). Both sides are off when unconfigured. `GET /health` is liveness (no I/O); `GET /ready` checks the DB (503 if down) and reports Redis (degrades only). Every `/chat` request writes a row to `query_audit_log` (latency, tokens, tools called, retrieved chunk IDs) plus one `llm_call_log` row per LLM call (node, provider, cost, latency, retry flag — see `docs/cost_latency_observability.md`). `GET /analytics/cost` exposes the aggregated cost/latency-by-node and retry-overhead dashboard data. `/metrics` and `/analytics/cost` require the `X-Admin-Token` header matching `ADMIN_TOKEN` (`require_admin`, constant-time compare; empty token = open, the old behaviour), API docs are disabled, and CORS methods/headers are narrowed (commit 2998b7c, 2026-12-06 vibe-check audit). **Guardrails (built on branch `guardrails`, not merged or deployed):** plan `docs/superpowers/plans/2026-12-06-guardrails.md`; phases 1–4 committed 2026-12-06 (last a3940a2). Deterministic zero-LLM-token layers: `agent/guardrails.py` pre-gate (normalise, scope, injection regex) as the graph entry node, a retrieval-similarity rail (`best_vector_similarity`), context spotlighting, plan validation and output scrubbing; ships in `shadow` mode. Eval gate (`eval/` guardrail set, 93 labelled rows, dev/test split) injection recall was lowered 95% → 63% to match measured held-out recall — the regexes generalise poorly to unseen paraphrases, and the held-out test split was used while tuning, so treat the figure as optimistic. `GUARD_TAU` still to be tuned from shadow logs.

### Database (`db/`)

Neon Postgres (free tier: 512 MB) with pgvector. Three tables: `papers`, `chunks` (768-dim HNSW index, nomic-embed-text-v2-moe), `query_audit_log`. `connection.py` owns the `AsyncConnectionPool` — configured with `check=AsyncConnectionPool.check_connection` and `max_lifetime=300` because Neon's serverless tier drops idle connections and an unchecked pool hands the dead one straight to a caller (a sustained-load run failed mid-request with "the connection is closed" / "SSL connection has been closed unexpectedly"); this is the pool-level counterpart to the per-request checkpointer fix described in `agent/graph.py`. `queries.py` holds the analytics layer; `apply_migration.py` runs a `.sql` file statement-by-statement in autocommit (needed because `VACUUM` and `CREATE INDEX CONCURRENTLY` can't run inside a transaction block) for machines with no `psql`.

**Storage (the 512 MB ceiling):** the database sat at 483 MB with 40k embedded chunks — a bulk `UPDATE` had already failed with `DiskFull` once. `db/migrations/003_halfvec_embeddings.sql` converts `chunks.embedding` from `vector(768)` (3080 bytes) to `halfvec(768)` (1544 bytes), halving both the stored payload and the HNSW index. **Applied 2026-09-08: 483 MB → 341 MB** (HNSW 156 → 78 MB, TOAST ~164 → 100 MB), headroom 29 MB → 171 MB, with no retrieval loss — 25 probe vectors returned identical top-10 neighbours before and after. Note the embeddings stay in TOAST: `TOAST_TUPLE_THRESHOLD` applies to the whole row, and with a ~901-byte `content` the row still exceeds 2 KB, so the heap barely moved (56 → 57 MB). Statement order is load-bearing — the `DROP INDEX` comes first because it frees the headroom the table rewrite needs. No deploy window is required: pgvector registers `vector → halfvec` as an *implicit* cast, so code still binding `%s::vector` keeps working against the converted column. Full rationale, rejected alternatives, rollback, and verification: `docs/storage.md`.

**Analytics design rules** (`db/queries.py`): aggregate in Postgres, never in the LLM. Every analytics function returns `(rows, summary)` where `summary` carries the pre-computed totals, and rows are capped at `MAX_ANALYTICS_ROWS = 200` — the reporter is handed the answer, not asked to sum a truncated result set. Day-window parameters go through `_clamp_days()` (1..3650). `_rows_to_dicts` is `async`: `AsyncCursor.fetchall()` returns a coroutine and must be awaited.

**pgvector note:** always use `register_vector_async(conn)` (not `register_vector`) with psycopg3 async connections.

### Ingestion (`ingestion/`)

**Corpus v2 (2026-11):** the corpus is a *sample* of arXiv, not a window: the ~10k most-cited cs.LG/AI/CL/CV papers per year for 2016–2024 (OpenAlex citation count — Semantic Scholar's keyless pool 429s — fetched once by `fetch_citations.py` into `data/citations.csv`) plus a uniform hash sample (`md5(arxiv_id) mod 10000 < threshold`, `sampling.py`) for 2025 onward where citations are too young to rank. `loader.py --per-year/--rank-file/--hash-from-year` applies both rules; `papers.citation_count` records the signal. `fetch_recent.py` is the nightly job (arXiv Atom API via `arxiv_api.py`, same hash rule, `insert_paper` upsert, eviction beyond `CORPUS_PAPER_BUDGET`, exit 1 over 400 MB). `reset_corpus.py` is the TRUNCATE-based wipe used for the reload (`rebalance.py --apply` is unusable on this tier: its CTAS backup cannot fit). The agent's `arxiv_search` tool fetches papers outside the sample live from the same API into `aux_results`, so "find this paper" works for all of arXiv while semantic search stays sample-bound. The reporter prompt says the corpus is a sample.

Two-stage pipeline:
1. `loader.py` — reads ArXiv JSONL snapshot, filters by category and quota, writes to `papers` table

**Date semantics (important):** `published_at` comes from `versions[0].created` (the RFC 2822 timestamp arXiv received v1), falling back to the `YYMM` prefix of the arXiv ID. It is *not* `update_date` — that field is the day the OAI metadata record was last touched, which is what `updated_at` stores. Loading `published_at` from `update_date` put 27.7% of the corpus in the wrong year and stamped 4,286 papers with 2019-2026, years in which this corpus (IDs 0704-1805) published nothing. `ingestion/backfill_dates.py` repairs rows loaded before the fix; `tests/test_publication_dates.py` guards it.
2. `pipeline.py` — batched architecture: buffers N papers, embeds `title + abstract` (`embed.document_text`) via `sentence-transformers` (nomic-embed-text-v2-moe), keeps the first 256 Matryoshka dims re-normalised (`embed.truncate_embedding`, `EMBED_DIM=256`), bulk-inserts into `chunks`. One chunk per abstract (`CHUNK_SIZE=4000` chars > arXiv's 1920 cap). `chunks` holds no text since migration 004: hybrid search reads `papers.abstract` and BM25 runs on `papers.search_tsv` (title + abstract). HNSW is not built by default — an exact scan at this size is fast and has better recall; build it only if the measured vector leg is over 100 ms (`docs/storage.md`, "Corpus v2")

**Cloud embedding:** `kaggle_ingestion.ipynb` is a self-contained notebook for running Stage 2 on Kaggle/Colab free T4 GPU (~7 min for 10k papers); its last cells measure DB size and the vector-leg `EXPLAIN ANALYZE` and optionally build HNSW. The M1 Mac is too slow for the MoE model without megablocks. Budget: ~3.5 KB per paper, keep the DB at or under 400 MB (~100k papers). Before the v2 reload the corpus was 50k papers from 2007–2018 with 40k embedded.

**Connector:** `ArxivAbstractConnector` streams papers from the `papers` table (includes `id` in SELECT to avoid redundant per-paper lookups).

### Knowledge Graph (`graph/`)

Additive layer over the existing vector/BM25 hybrid retrieval — not a replacement.
`neo4j_client.py` owns a singleton async Neo4j driver (same lazy-singleton pattern
as `db/connection.py`'s pool). `graph_sync.py` reads `papers` (arxiv_id, title,
authors, categories) and MERGEs `(:Paper)-[:AUTHORED_BY]->(:Author)` and
`(:Paper)-[:HAS_CATEGORY]->(:Category)` into Neo4j AuraDB (free tier);
idempotent, safe to re-run after new ingestion batches. No citation graph —
the ArXiv metadata snapshot has no reliable reference data.

The `graph_query` agent tool answers relational questions ("what else has this
author published," "who are their co-authors," "what's in this category") via
a small fixed set of parameterized Cypher templates in `agent/tools.py` — not
LLM-generated Cypher, so a malformed or unbounded query can never reach the
database. The Planner node picks `graph_query` vs `rag_retrieval` the same way
it already picks among the other three tools.

**Postgres fallback (`db/queries.py`: `papers_by_author`, `coauthors`,
`papers_in_category`).** Neo4j is the primary backend but not a hard dependency:
the AuraDB free instance is deleted after inactivity, and when that happened the
whole tool went down. `graph_query_tool` now tries Neo4j only when `NEO4J_URI`
is set, and falls back to Postgres on exception *or on an empty result*.

Both backends tokenize the author name and require every token to match, so they
return the same rows and the fallback is invisible to the caller.
`db.queries.author_tokens` is the single source of that tokenization: Postgres
wraps the tokens as `%tok%` and applies `a ILIKE ALL(%s)` over
`UNNEST(p.authors)`; the Cypher templates lowercase them and require
`all(t IN $tokens WHERE toLower(a.name) CONTAINS t)`. The author templates
deliberately do *not* match `{name: $value}` — an exact match looked right but
never fired, because the graph stores names surname-first with affiliations
("Bengio Yoshua Universite de Montreal") while the planner emits natural order
("Yoshua Bengio"). Every author query therefore returned zero rows and fell
through to Postgres, so Neo4j was never the backend that actually answered.
An empty token list short-circuits before opening a session, since
`CONTAINS ''` would otherwise match every author in the graph. Both
`papers.authors` and `papers.categories` are `TEXT[]`, so this needs no new tables.

### Evaluation (`eval/`)

`golden_set.json` — 26 Q/A pairs (q021–q026 are post-2021 topics added for corpus v2; whether each of the first 20 still retrieves evidence is checked after the reload). `run_ragas.py` runs RAGAS against live DB; CI gate thresholds: faithfulness ≥ 0.80, answer_relevancy ≥ 0.80, context_precision ≥ 0.80 (CI scores the first 6 questions). `check_thresholds()` treats NaN scores as a hard failure, not a silent pass. The judge LLM (`--judge-model`, default `openai/gpt-oss-120b`, chosen 2026-12-02 for faithfulness; chat completions only) runs on Groq, not NVIDIA NIM — NIM's free-tier queue proved too slow/unreliable for CI (individual judge calls observed taking 30s–15min, occasionally failing outright), while Groq answers generation calls in this same pipeline in under a second. The judge model is deliberately outside the generation chain (`qwen/qwen3.8-27b` → `gpt-oss-20b` → NIM), so it never grades its own answers, and since Groq tracks daily token quota per model, judging keeps its own TPD budget. Smaller judge models were rejected earlier (on NIM): 8B reproducibly echoes the JSON schema instead of a filled instance under `instructor`'s structured-output prompting. Embeddings run on Gemini (`gemini-embedding-001` via its OpenAI-compatible endpoint, rate-limited to 60 rpm client-side). They used to go through NIM, but every NIM embedding model — `nv-embedqa-e5-v5` included — now returns `410 Gone`, which surfaced as `answer_relevancy: nan` and a failed gate rather than an obvious outage. Groq still has no embeddings endpoint. Metrics logged to DagsHub MLflow.

Note: running `run_ragas.py` locally on Python 3.14 exits 1 *after* printing a passing gate — `nest_asyncio` raises `RuntimeError: Timeout should be used inside a task` during asyncio teardown. CI pins Python 3.11 and is unaffected; read the gate verdict, not just the exit code, when running locally.

### Tests (`tests/`)

`conftest.py` stubs `psycopg`, `psycopg_pool`, `pgvector`, `torch`, and `sentence_transformers` so the full test suite runs locally without Docker. 242 tests, 0 skipped. `test_usage.py` covers `GET /usage` (read-only, auth, disabled and Redis-fallback paths). `test_auth.py` covers JWT verification (ES256 via JWKS, HS256, expired/wrong aud/iss/anonymous/forged/alg-none) and the auth gate (401, per-user session scoping and daily quota). `test_production_hardening.py` covers the Redis rate limiter and its fallback, admission control slot release, `/ready`, and request IDs. `PYTHONPATH=.` is required (set in CI env). `test_contextual_retrieval.py` covers embed prefix logic, reranker ordering/fallback, and BM25 query sanitization. `test_graph.py` covers the Neo4j driver singleton, graph sync idempotency, author-name tokenization, and the Neo4j → Postgres fallback paths. `test_gateway.py` covers the 3-tier Groq → NVIDIA NIM → Gemini fallback chain. `test_agent.py` covers `aux_results` routing and context rendering. `test_migration_runner.py` covers the migration SQL splitter (dollar-quoted bodies, string literals, statement ordering in 003).

### Frontend (`frontend/`)

React 18 + Vite. `VITE_API_URL` env var points to the HF Space backend. Deployed to Vercel with root directory set to `frontend/`.

UI plan and rationale: `docs/ui-plan.md`. `App.jsx` is only the wiring (SSE `sendMessage`, store, shortcuts); presentation lives in `Sidebar`/`UsageMeter`/`Message`/`Composer`/`RunTrace`/`Welcome`, styled by CSS tokens in `theme.css`. **Chat history is client-side**: `conversations.js` (pure, unit-tested with `npm run test:unit`) keeps up to 30 conversations × 50 messages in `localStorage` under `research-agent-conversations-v2:<user_id|anon>`, migrating the old `research-agent-history-v1` blob once. Each conversation keeps its own `session_id`, and a late SSE answer is appended to the conversation that asked it, not the active one. **Usage meter**: `GET /usage` (read-only, never consumes quota, never 500s — degrades to `{"enabled": false}`) reports the per-user *daily question* count from the same `quota:day:<user_id>` Redis key `/chat` increments; `useUsage` refetches after every run rather than guessing on a 429, since the per-minute and daily 429s look alike. `frontend/vercel.json` CSP allows Google Fonts (Newsreader) in `style-src`/`font-src`.

Release, rollback, staging and observability runbook: `docs/operations.md`.

## Key Environment Variables

```
DATABASE_URL              # Neon postgres connection string
UPSTASH_REDIS_REST_URL    # Upstash REST endpoint
UPSTASH_REDIS_REST_TOKEN  # Upstash auth token
GROQ_API_KEY              # Primary LLM
NVIDIA_NIM_API_KEY        # Second-tier LLM fallback + RAGAS judge (chat + embeddings)
GEMINI_API_KEY            # Third-tier LLM fallback
GROQ_MODEL / NIM_MODEL    # Optional model-pin overrides (swap a retired model without a deploy)
NEO4J_URI                 # Neo4j AuraDB connection URI (graph_query tool)
NEO4J_USER                # Neo4j AuraDB username
NEO4J_PASSWORD            # Neo4j AuraDB password
DAGSHUB_TOKEN             # MLflow tracking
DAGSHUB_REPO              # username/reponame for MLflow
HF_SPACE_URL              # GitHub secret for CI keep-alive ping + scheduled /ready poll
OTEL_EXPORTER_OTLP_ENDPOINT / OTEL_EXPORTER_OTLP_HEADERS  # optional trace export
```

## CI (`.github/workflows/`)

`ci.yml` — checks run on PRs (and manual dispatch) only; a push to main runs just `deploy-space` and `keep-alive`, so anything pushed straight to main deploys unchecked (fine for small CI/docs fixes, with `[skip ci]`). Six jobs: `lint-and-test` (ruff + pytest, no secrets needed), `dependency-audit` (`pip-audit` with ID-pinned, commented ignores for unfixable findings + `npm audit --audit-level=high` + frontend build), `frontend-e2e` (Playwright against the built UI with `/chat/stream` mocked via `page.route` — no secrets, no quota; desktop + mobile viewports; plus `playwright.auth.config.js`, a second build with Supabase config that checks the sign-in gate and the Bearer header), `ragas-quality-gate` (PRs only; runs against live Neon DB, requires all secrets), `deploy-space` (push to main: non-forced `git push` of main to the HF Space, needs the `HF_TOKEN` secret; merge PRs with a **merge commit**, since a squash breaks the fast-forward, and a `[skip ci]` merge message skips the deploy), `keep-alive` (pings `HF_SPACE_URL/health` on push to main). `scheduled.yml` — every 6h polls `HF_SPACE_URL/ready` (keeps the free Space from sleeping and alerts if it's down); daily runs `scripts/probe_models.py`, one real 16-token completion per pinned model, because providers retire free models silently and `/models` lists models that 410. `backup.yml` — nightly GPG-AES256-encrypted dump (excludes chunk embeddings), kept 7 days as a CI artifact. `supabase-keepalive.yml` — daily, five reads of the `keepalive` table with the anon key (twice a week was not enough: paused 2026-11-27) (bare `/rest/v1/` returns 401) so the free Supabase project isn't paused. `monitoring/drift.py` is a stub; drift checks are not implemented. Merge doc-only PRs with `[skip ci]` because the RAGAS gate is flaky under Groq rate limits. Do not open PRs unless asked.

## Interview prep docs

This repo is public. Always save interview prep docs (Q&A, STAR scripts, code walkthroughs, company research, study notes) to the private repo `V1cky16112003/interview-prep`, in a folder named after the source project. Never commit them here, on any branch. If that repo isn't reachable from the session, ask for access rather than saving them here. Before pushing, check that the diff and `git log origin/main..HEAD` contain none.
