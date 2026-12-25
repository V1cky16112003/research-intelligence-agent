---
title: Research Intelligence Agent
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# Research Intelligence Agent

Ask a question about machine-learning research in plain English and get a cited answer. The agent decides whether to search paper abstracts, run a real SQL aggregate, walk the author graph, query arXiv live, or search the web. Answers built from retrieved abstracts are checked against them before they are final.

The corpus is a sample of arXiv cs.LG, cs.AI, cs.CL and cs.CV, about 82,700 papers when last measured (December 2026): the 7,500 most-cited per year for 2016-2024 (OpenAlex counts) plus a hash sample of 2025 onward, kept current nightly from the arXiv API. The whole stack runs on free tiers.

**Live:** [UI](https://frontend-vert-eight-61.vercel.app/) (sign-in required) · [API](https://v1cky1611-research-agent.hf.space/ready)

---

## What you can ask

| Kind of question | Example | What answers it |
|---|---|---|
| Meaning / findings | "How do GANs suffer from mode collapse, and what fixes were proposed?" | Hybrid search over titles and abstracts |
| Counts and trends | "How many cs.LG papers were published per month in 2017?" | Aggregate SQL in Postgres, not an LLM guess |
| Relationships | "Who are Yoshua Bengio's most frequent co-authors?" | Neo4j graph, with a Postgres fallback |
| A paper outside the sample | "Find the paper that introduced ..." | Live arXiv API search |
| Outside the papers | Anything the abstracts can't answer | DuckDuckGo web search |

Answers from retrieved papers carry their sources (arXiv ID, title, authors), and SQL answers show the underlying table.

---

## The chat UI

- **History sidebar.** Conversations are grouped Pinned / Today / Yesterday / Previous 7 days / Older. Search, rename, pin and delete them. Each conversation keeps its own agent session, so a follow-up continues the right thread.
- **Usage left.** A gauge shows how many of your daily questions remain and when the window resets. It reads a read-only `GET /usage`, so checking it never costs a question.
- **Live run trace.** While the agent works you see Planner → Executor → Critic → Reporter fill in, then the answer with source cards.
- **Shortcuts.** `Cmd/Ctrl+K` searches chats, `Cmd/Ctrl+Shift+O` starts a new one. On phones the sidebar is a drawer.

History is stored in your browser, per user. Clearing site data clears it. Design notes and what was left out: [`docs/ui-plan.md`](docs/ui-plan.md).

---

## How it works

```
React UI (Vercel)
      │  Supabase sign-in (GitHub OAuth / email link)
      ▼
FastAPI  /chat  /chat/stream  /usage      (Hugging Face Spaces, Docker, port 7860)
  per-user rate limit · daily quota · admission control · CORS allowlist
      │
      ▼
LangGraph:   Planner → Executor → Reporter → Critic
                         ▲                      │
                         └── RETRY (up to 3) ───┘── PASS → answer

Executor tools:
   rag_retrieval    pgvector + BM25, fused with RRF
   sql_analytics    aggregates computed in Postgres
   graph_query      Neo4j, Postgres fallback
   arxiv_search     live arXiv API
   web_search       DuckDuckGo

Neon Postgres (pgvector, halfvec) · Neo4j AuraDB · Upstash Redis · LangGraph checkpoints
```

- **Retrieval.** pgvector cosine search and BM25 are fused with reciprocal rank fusion over a 6x candidate pool, and the top 8 go to the model. There is no LLM rerank step. Plain semantic questions also skip the planner's LLM call.
- **Analytics are computed, not generated.** Aggregates run in Postgres and arrive pre-summed, so the model reports a number instead of adding up a truncated table.
- **Graph queries use fixed Cypher templates.** The model never writes Cypher. If Neo4j is unset, unreachable or returns nothing, the same question runs against Postgres.
- **The Critic loop.** By default the Critic is a rule-based grounding check with no LLM call (citation range, numbers, word support, relevance; measured in [`docs/critic_eval.md`](docs/critic_eval.md)). `CRITIC_MODE=llm` swaps in an LLM judge. A failed check sends the Executor back for more evidence, up to three times. It skips the loop for SQL, graph, arXiv and web results, where re-running retrieval can't help.
- **LLM gateway.** Groq (`qwen/qwen3.8-27b`) → NVIDIA NIM (`nvidia/nemotron-3.5-bolt-e4b`) → Gemini (`gemini-3.5-flash-lite`). A 429 fails over immediately instead of waiting out a backoff, and a circuit breaker skips a tier that is rejecting requests. Responses are cached in Upstash Redis.
- **Observability.** Every request writes an audit row (latency, tokens, tools, chunk IDs) and every LLM call writes a cost/latency row, exposed at `GET /analytics/cost` (needs an `X-Admin-Token` header matching `ADMIN_TOKEN`; with no token configured it returns 404). OpenTelemetry traces export when `OTEL_EXPORTER_OTLP_ENDPOINT` is set.

### Tech stack

| Role | Tool |
|---|---|
| Agent | LangGraph |
| LLMs | Groq → NVIDIA NIM → Gemini |
| Embeddings | nomic-embed-text-v2-moe, 256-dim Matryoshka slice |
| Vector + SQL | Neon Postgres, pgvector (halfvec) |
| Graph | Neo4j AuraDB |
| Cache, rate limits | Upstash Redis (REST) |
| Auth | Supabase (JWT verified in the API) |
| Evaluation | RAGAS, DagsHub MLflow |
| API host | Hugging Face Spaces (Docker) |
| UI | React 18 + Vite on Vercel |

### Scope and limits

- SQL analytics and semantic search cover the whole loaded sample. The Neo4j graph can hold less, because writes stop at AuraDB's free-tier caps. Neon's free tier caps storage at 512 MB; see [`docs/storage.md`](docs/storage.md).
- Search reads titles and abstracts, not full paper text.
- Free-tier LLM quotas are the real throughput ceiling. The API admits 4 concurrent agent runs and rejects the rest with `503` plus `Retry-After`, because more only turns into provider `429`s.
- Each signed-in user gets 100 questions per 24 hours and 20 requests per minute (both configurable).

---

## Run it locally

You need Docker, a Postgres database with pgvector (a free Neon project works) and a Groq API key.

```bash
git clone https://github.com/V1cky16112003/research-intelligence-agent.git
cd research-intelligence-agent
cp .env.example .env          # set GROQ_API_KEY and DATABASE_URL at minimum
docker-compose up --build

curl http://localhost:7860/health
curl http://localhost:7860/ready
```

Auth is off until you set `SUPABASE_URL`, so a local API accepts requests without a token:

```bash
curl -X POST http://localhost:7860/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the key findings on attention in transformers?"}'
```

**Load data** (the [Cornell ArXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) on Kaggle). The app applies `db/schema.sql` at startup, so a fresh database needs no migration step.

```bash
# Citation counts used to rank 2016-2024
docker-compose exec app python -m ingestion.fetch_citations \
  --file /path/to/arxiv-metadata-oai-snapshot.json --out data/citations.csv

# Stage 1: papers into Postgres
docker-compose exec app python -m ingestion.loader \
  --file /path/to/arxiv-metadata-oai-snapshot.json --categories cs.LG,cs.AI,cs.CL,cs.CV \
  --min-year 2016 --per-year 7500 --rank-file data/citations.csv --hash-from-year 2025

# Stage 2: embed (slow on CPU; kaggle_ingestion.ipynb runs it on a free GPU)
docker-compose exec app python -m ingestion.pipeline --limit 100000
```

The full reload runbook is in [`docs/operations.md`](docs/operations.md#corpus-reload-v2-most-cited-papers-per-year).

**Run the UI:**

```bash
cd frontend && npm ci
VITE_API_URL=http://localhost:7860 npm run dev
```

The full command reference (migrations, date backfill, graph sync, evaluation) is in [`CLAUDE.md`](CLAUDE.md).

---

## Testing

```bash
ruff check . --ignore E501,E402
PYTHONPATH=. pytest tests/ -v --tb=short     # no Docker, heavy deps are stubbed

cd frontend
npm run test:unit                            # conversation store
npm run test:e2e                             # Playwright, API mocked
```

CI (`.github/workflows/ci.yml`) runs these checks on pull requests (and on manual dispatch):

| Job | What it checks |
|---|---|
| Lint & Unit Tests | `ruff` and `pytest` |
| Dependency Audit | `pip-audit`, `npm audit`, frontend build |
| Frontend E2E | Playwright on desktop and mobile viewports, plus a Supabase-auth build |
| RAGAS Quality Gate | Faithfulness, answer relevancy and context precision must each score at least 0.80 on 12 golden-set questions, against the live database (not run for forks) |

A push to `main` runs no checks: it deploys `main` to the Hugging Face Space (needs the `HF_TOKEN` secret) and pings it. Merge PRs with a merge commit, because the Space push is not forced and a squash breaks the fast-forward. Do not put `[skip ci]` in the merge message of a change that should ship: it skips the deploy too. Vercel deploys the UI from `main` on its own.

Scheduled jobs poll `/ready` every 6 hours (this also keeps the free Space awake), probe every pinned LLM model daily because providers retire free models silently, ingest new arXiv papers nightly, and take a nightly database backup, encrypted with GPG (AES256) and kept as a CI artifact for 7 days. A separate workflow (`supabase-keepalive.yml`) reads a `keepalive` table through the Supabase REST API five times every 4 hours, because Supabase pauses free projects that get less than a few database requests a day over a week (two reads a week was not enough). It needs the `SUPABASE_URL` and `SUPABASE_ANON_KEY` repository secrets and a one-row `keepalive` table with row-level security on and a public `select` policy. The bare `/rest/v1/` endpoint returns 401 for the anon key, so it can't be used instead.

A RAGAS run that fails with `judge errored on N sample(s)` is Groq's free-tier rate limit, not a quality drop. Rerun it when no other CI run is going.

---

## Project layout

```
app/          FastAPI app, settings, Supabase JWT verification
agent/        LangGraph nodes, tools, LLM gateway, Redis client, tracing
db/           Connection pool, analytics queries, migrations
graph/        Neo4j client and knowledge-graph sync
ingestion/    ArXiv loader, citation fetch, embedding pipeline, nightly delta
eval/         RAGAS and Critic evaluation sets and runners
monitoring/   Embedding drift check (Evidently), not implemented yet
scripts/      Daily LLM model probe
frontend/     React chat UI and Playwright tests
docs/         operations, security, storage, cost/latency, Critic eval, UI plan
tests/        Backend tests
.github/      CI, scheduled checks, nightly backup
```

Operations runbook (deploys, rollback, staging, observability): [`docs/operations.md`](docs/operations.md). Security model: [`docs/security.md`](docs/security.md).

---

## Contributing

Issues and pull requests are welcome. Run the lint and test commands above first.

## License

MIT. See [LICENSE](LICENSE).
