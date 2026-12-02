# Operations runbook

Everything here runs on free tiers: GitHub Actions, Vercel Hobby, Hugging Face
Spaces (CPU basic), Neon free, Upstash free, and an optional free OTLP backend.

## Release

1. Merge to `main`. CI runs lint + unit tests, dependency audit, Playwright E2E,
   and the RAGAS gate. Vercel deploys the frontend from `main` automatically.
2. Tag the release so rollback has a named target:
   `git tag -a v1.N.0 -m "..." && git push origin v1.N.0`
3. Deploy the backend: `git push space main`. The Space rebuilds the Docker image
   (several minutes; the embedding model warms during startup).
4. Verify: `curl $HF_SPACE_URL/ready` should return
   `{"ready": true, "checks": {"database": "ok", "redis": "ok", ...}}`.

## Backups

`.github/workflows/backup.yml` runs `pg_dump` nightly (03:23 UTC) and uploads an
**AES-256 encrypted** `backup-YYYY-MM-DD.dump.gpg` as an Actions artifact, kept 7 days.
The repo is public, so the passphrase is mandatory: set it once and store it in your
password manager, because a secret can't be read back.

```bash
gh secret set BACKUP_PASSPHRASE        # prompts; paste a long random string
```

Scope: everything except `chunks` row data (schema is kept). Those rows are almost all
embeddings and would blow the 500 MB artifact quota; rebuild them from `papers` with
`ingestion.pipeline`. `papers`, `query_audit_log`, `llm_call_log` are fully covered.

Restore (needs a `postgresql-client` matching the server and a scratch database):

```bash
gh run download -n db-backup && gpg -d backup-YYYY-MM-DD.dump.gpg > backup.dump
pg_restore --no-owner -d "$TARGET_DATABASE_URL" backup.dump   # target needs CREATE EXTENSION vector
```

## Rollback

- **Backend:** `git push --force space v1.(N-1).0:main`, then re-check `/ready`.
  (Force is required because the Space's `main` moves backwards.)
- **Frontend:** in Vercel → Deployments, pick the previous production deployment →
  *Promote to Production*. Instant, no rebuild.
- **Database migrations** are forward-only; each file in `db/migrations/` documents
  its own rollback (see `docs/storage.md` for 003).

## Staging

- **Frontend:** every PR gets a Vercel preview URL automatically. Previews call the
  production API unless `VITE_API_URL` is overridden for the Preview environment.
- **Backend:** duplicate the Space (Hugging Face → *Duplicate this Space*, free),
  point it at the same secrets or a Neon branch (`neon branches create`, free tier
  allows branches), then add the preview origin to `ALLOWED_ORIGINS`. Not set up yet:
  it doubles Groq quota consumption against the same keys.

## Observability

| Signal | Where |
|---|---|
| Liveness / readiness | `GET /health` (no I/O), `GET /ready` (DB + Redis). Polled every 6h by `.github/workflows/scheduled.yml`; a failed run emails the repo owner. |
| Logs | JSON lines on stdout (HF Space → *Logs*). Every line has `request_id`; the same ID is returned as `X-Request-ID`. Set `LOG_FORMAT=text` locally. |
| Traces | One `agent.run` span per request, one `node.<name>` child per planner/executor/critic/reporter step (plan, critic verdict, LLM call count, providers, tokens). Enable by setting `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_EXPORTER_OTLP_HEADERS` as Space secrets — e.g. Grafana Cloud free tier (OTLP gateway URL, `Authorization=Basic <base64 instanceId:token>`) or Honeycomb free (`https://api.honeycomb.io`, `x-honeycomb-team=<key>`). Unset = no-op. |
| Cost / latency | `GET /analytics/cost` (from `llm_call_log`); see `docs/cost_latency_observability.md`. |
| Model retirement | Daily `scripts/probe_models.py` in `scheduled.yml`; fails on any non-429 error from a pinned model. Fix with the `GROQ_MODEL` / `NIM_MODEL` secrets, no deploy. |

GitHub emails the repo owner on a failed scheduled run by default — that is the
alerting path. Check *Settings → Notifications → Actions* if those emails stop.

## Load shedding

`MAX_CONCURRENT_CHATS` (default 4) returns `503 Retry-After: 15` past capacity, and
`CHAT_RATE_LIMIT_PER_MINUTE` (default 20/IP) returns `429 Retry-After: 60`. Both are
env vars on the Space; changing them is a restart, not a deploy. The frontend shows
the API's `detail` text for either.

## Enabling Supabase Auth (one-time)

Order matters: if the backend requires tokens before the frontend sends them, the
live site 401s every question.

1. Create a free project at supabase.com. *Authentication → Sign In / Providers*:
   enable **GitHub** (create a GitHub OAuth app; callback URL is shown on that page)
   and keep **Email**. Leave **anonymous sign-ins off**.
2. *Authentication → URL Configuration*: Site URL = the Vercel production URL; add
   `http://localhost:5173` to Redirect URLs for dev.
3. Vercel env (Production + Preview): `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`
   (*Project Settings → API*; the anon key is public by design),
   `VITE_SUPABASE_OAUTH_PROVIDERS=github`. Redeploy and confirm the sign-in screen.
4. HF Space secret: `SUPABASE_URL`. Only if the project still uses the legacy HS256
   secret, also `SUPABASE_JWT_SECRET`. Restart, then confirm an unauthenticated
   `curl -X POST $HF_SPACE_URL/chat -d '{"query":"x"}' -H 'content-type: application/json'`
   returns 401 and a signed-in question works.

Rollback: delete `SUPABASE_URL` from the Space (API opens again), then the Vercel vars.
The built-in mailer sends ~2 emails/hour on the free tier; add custom SMTP (e.g. a
free Resend account) if magic links matter.

## Corpus reload (v2: most-cited papers per year)

Plan of record and rationale: `docs/storage.md` ("Corpus v2") and the execution
plan doc. Vector search returns nothing between steps 3 and 6, so pick a quiet
window. Every command needs `DATABASE_URL` and `PYTHONPATH=.`.

1. **Snapshot.** `kaggle datasets download -d Cornell-University/arxiv --unzip`
   into `~/datasets/arxiv-<yyyy-mm>/` (≈5.5 GB, refreshed weekly).
2. **Citations.** `python -m ingestion.fetch_citations --file <snapshot> --out data/citations.csv`
   (2016–2024, ~319k papers; resumable). Uses OpenAlex. Get a free key
   (openalex.org → Settings → API key) and export it as `OPENALEX_API_KEY`: keyless
   access shares a $0.10/day budget per IP (~50k papers/day, and it runs out), a key
   gets $1/day, enough for the whole run in well under an hour. OpenAlex returns the
   *journal* DOI for published papers, so the arXiv ID is matched through
   `locations` as well; a run from before 2026-12-02 stores 0 for most published
   papers (~60% zeros). Repair with `--redo-zeros` (re-fetches only zero rows,
   keeps `citations.bak.csv`). A healthy file has ~5% zeros.
3. **Backup, then reset.** Trigger `backup.yml` manually. Then
   `python -m ingestion.reset_corpus` (dry-run) and `--apply`: drops the HNSW
   index and TRUNCATEs `chunks` and `papers`. Do not use `rebalance.py --apply`.
4. **Migrate.** `python -m db.apply_migration db/migrations/004_corpus_v2.sql`.
   Deploy the branch to the Space right after (`git push space main`); the old
   query reads `chunks.content`, which no longer exists.
5. **Load.** `python -m ingestion.loader --file <snapshot> --categories cs.LG,cs.AI,cs.CL,cs.CV --min-year 2016 --per-year 10000 --rank-file data/citations.csv --hash-from-year 2025`.
   Note the printed hash thresholds: set the 2025+ value as the repo variable
   `CORPUS_HASH_THRESHOLD` so the nightly job samples at the same density.
6. **Embed.** Kaggle T4, `kaggle_ingestion.ipynb`, Run All (~70 min for 100k).
   Resumable: already-embedded papers are skipped.
7. **Measure.** Last notebook cells: size and the vector-leg `EXPLAIN ANALYZE`.
   Abort rule: over 400 MB, evict the lowest-cited papers before anything else.
   Over 100 ms on the vector leg, build HNSW (cell provided).
8. **Graph.** Wipe Neo4j (`MATCH (n) DETACH DELETE n` in batches) and
   `python -m graph.graph_sync --limit 150000`. AuraDB free caps at 200k nodes.
9. **Caches.** Upstash `FLUSHDB`; cached answers describe the old corpus.
10. **Golden set.** Re-run `python -m eval.run_ragas --limit 20`, replace
    questions whose evidence is gone, add post-2021 ones. The CI gate is red
    until this lands.

Nightly upkeep after that is the `nightly-ingest` job in `scheduled.yml`:
`ingestion.fetch_recent` (arXiv API → hash sample → upsert → evict → size check),
then `ingestion.pipeline` on CPU, then `graph.graph_sync --since-hours 36`.
Run it once by hand (`workflow_dispatch`) after the reload to confirm.
