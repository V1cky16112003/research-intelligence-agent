# Storage: living inside Neon's 512 MB free tier

## The problem

The database sat at **483 MB of a 512 MB ceiling** — 29 MB of headroom, on a
corpus that was only 80% embedded (40,000 of 50,000 papers had chunks).

That is not merely "nearly full". It had already caused a production failure:
the `published_at` backfill hit `DiskFull` partway through a bulk `UPDATE`,
because an update writes new row versions before the old ones can be vacuumed.
Any operation that temporarily doubles a chunk of the table — a backfill, a
re-index, a restore — had no room to run. Embedding the remaining 10,000 papers
was out of the question.

### Where the space went

| Relation | Total | Notes |
|---|---:|---|
| `chunks` | 395 MB | 56 MB heap · 175 MB indexes · ~164 MB TOAST |
| `papers` | 78 MB | 50,000 rows, metadata only |
| everything else | ~2 MB | audit log, LLM call log, LangGraph checkpoints |

Inside `chunks`, the embeddings were the whole story:

| Component | Size |
|---|---:|
| `chunks_embedding_hnsw` (HNSW over fp32) | 156 MB |
| embedding payload (TOAST) | ~123 MB |
| `chunks_content_tsv_gin` (BM25) | 17 MB |
| content + metadata | ~56 MB |

Two earlier ideas were investigated and rejected on evidence:

- **Prune redundant chunks.** There are none. The table holds 40,001 rows for
  40,000 papers — one chunk per paper, each the sole retrieval representation of
  that paper. Deleting chunks removes papers from the index; it does not reclaim
  slack. (`context` is 100% NULL and every `section_title` is `'abstract'`, so
  there is no redundancy hiding there either.)
- **Recency-stratified rebalance** (`ingestion/rebalance.py`). Its premise was an
  artefact of the `published_at` corruption: it exists to re-weight the corpus
  toward post-2021 papers, and once the dates were repaired the corpus turned out
  to end at 2018-05-16 with **zero** post-2021 papers. The tool now refuses to
  run without `--force`.

## The fix: fp32 → fp16 vectors

`db/migrations/003_halfvec_embeddings.sql` converts `chunks.embedding` from
`vector(768)` to `halfvec(768)`.

A `vector(768)` occupies 3080 bytes; a `halfvec(768)` occupies 1544. Both the
stored payload and the HNSW index built over it halve.

The embeddings stay in TOAST either way. An earlier draft of this document
claimed fp16 would bring them back inline because 1544 bytes is under the 2 KB
threshold — that is wrong, and the applied migration confirms it: the `chunks`
heap was 56 MB before and 57 MB after. `TOAST_TUPLE_THRESHOLD` applies to the
whole row, not to one attribute. The average row here is a 901-byte `content`
plus the embedding, so at 1544 bytes the row is still ~2.5 KB and Postgres
still pushes its widest attribute out of line. The win is that the out-of-line
payload is half the size (164 MB → 100 MB), not that it moved.

Measured, on the live database (2026-09-08):

| | Before | After |
|---|---:|---:|
| Database total | 483 MB | **341 MB** |
| `chunks` total | 395 MB | 252 MB |
| — heap | 56 MB | 57 MB |
| — TOAST | ~164 MB | 100 MB |
| — HNSW index | 156 MB | 78 MB |
| Headroom under 512 MB | 29 MB | **171 MB** |

The migration took 57 seconds end to end: 0.0s to drop the index, 16.3s for the
column rewrite, 40.2s to rebuild HNSW, 0.4s to vacuum.

### Why this is safe

fp16 carries about three decimal digits of precision. The embeddings are
L2-normalised `nomic-embed-text-v2-moe` outputs, so every component lies in
[-1, 1] — the range fp16 represents most accurately — and cosine ranking depends
only on the *relative order* of scores, not their absolute values. On top of
that, `rag_retrieval` over-fetches 16 candidates and LLM-reranks down to 8, so
the pipeline already tolerates small perturbations in ANN ordering.

This is pgvector's own recommended approach for shrinking an index, but it was
verified rather than assumed: top-10 neighbour sets for 25 fixed probe vectors
were captured before the migration and re-measured after (see "Verification").

**Result: no measurable retrieval loss.** Mean overlap@10 was 1.000, minimum
overlap@10 was 1.000, and the exact nearest neighbour was preserved for 25 of
25 probes. Every probe returned an identical top-10 to the fp32 index.

### Why the statement order matters

The index is dropped **first**. That frees 156 MB, and it is the only reason the
rest of the migration fits under the ceiling at all — a table rewrite needs room
for both the old and new copies at once. Between the `DROP` and the `CREATE`,
vector search degrades to a sequential scan over 40k rows: still correct, just
slower. Do not reorder the statements.

The application does not need to be stopped. pgvector registers `vector ->
halfvec` as an **implicit** cast, so an instance still running the old
`%s::vector` parameter cast keeps working against the converted column.

## Running it

```bash
psql $DATABASE_URL -f db/migrations/003_halfvec_embeddings.sql
```

If there is no local `psql` client, use the in-repo runner instead — it executes
the same file statement-by-statement in autocommit, which is required here
because the final `VACUUM` cannot run inside a transaction block:

```bash
# print the statements without touching the database
PYTHONPATH=. python3 -m db.apply_migration db/migrations/003_halfvec_embeddings.sql --dry-run

# apply (DATABASE_URL from the environment or .env)
DATABASE_URL="postgresql://..." PYTHONPATH=. python3 -m db.apply_migration \
  db/migrations/003_halfvec_embeddings.sql
```

Roughly a minute at 40k rows, most of it the HNSW rebuild. `ALTER TABLE` holds
an `ACCESS EXCLUSIVE` lock on `chunks` for the rewrite.

**Rollback.** The conversion is reversible in the same shape — `ALTER TABLE
chunks ALTER COLUMN embedding TYPE vector(768)`, then recreate the index with
`vector_cosine_ops`. It is lossy, though: values that went through fp16 do not
regain the precision they had before, so a rollback restores the type and the
disk usage, not the original numbers.

## Verification

```bash
# column type and index opclass
psql $DATABASE_URL -c "\d+ chunks"

# the index is actually being used (expect an Index Scan, not a Seq Scan)
psql $DATABASE_URL -c "EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 10"
```

Confirmed after the applied migration: the column reports `halfvec`, and the
plan is `Index Scan using chunks_embedding_hnsw`, not a sequential scan.
All four agent tool paths (`rag_retrieval` ×2, `sql_analytics`, `graph_query`)
were re-run end to end against the converted column with **no code change** —
the implicit `vector -> halfvec` cast means `%s::vector` bindings still work.

## What the headroom is for

171 MB free is enough to embed the remaining 10,000 papers (bringing the corpus
to full coverage at roughly 420–450 MB) and still leave room for a bulk `UPDATE`
to run without hitting `DiskFull` again. That is a tighter margin than the
earlier ~210 MB estimate, because the embeddings stayed in TOAST rather than
moving inline — plan the next ingestion batch against 171 MB, not 210 MB.

If the corpus later grows past that, the next levers in order of preference are:
binary quantization for the index only (keeping halfvec for reranking), dropping
`chunks.content` in favour of joining `papers.abstract` at query time, and
finally a paid Neon tier.

## Corpus v2 (2026-11): 256-dim vectors, no duplicated text, HNSW optional

The reload to the most-cited papers per year (plan: `docs/operations.md`,
"Corpus reload") changed the per-paper footprint, which is what sets how many
papers fit. `db/migrations/004_corpus_v2.sql` does three things:

1. `chunks.embedding` becomes `halfvec(256)`. nomic-embed-text-v2-moe is
   Matryoshka-trained, so the first 256 of its 768 dims, re-normalised, are a valid
   embedding (Nomic reports ~1–2 benchmark points of loss). Vector payload drops
   from 1544 to 520 bytes and the row now sits under the 2 KB TOAST threshold, so
   the vector lives inline. `ingestion.embed.truncate_embedding` does the slice
   for both documents and queries; `EMBED_DIM=256`.
2. `chunks.content`, `context` and `content_tsv` are gone. One chunk per abstract
   meant `content` was a copy of `papers.abstract`. BM25 now runs over
   `papers.search_tsv` (title + abstract) and the hybrid query returns
   `papers.abstract AS content` so the reranker and reporter are unchanged.
3. No HNSW by default. The index is only an accelerator for the vector leg; an
   exact scan over ~100k × 256 dims is tens of milliseconds and strictly better
   recall. Measure first (the last notebook cell runs `EXPLAIN ANALYZE`); build
   the index only if the leg is over 100 ms.

| Per paper | v1 (halfvec 768, text in chunks) | v2 with HNSW | v2 without HNSW |
| --- | --- | --- | --- |
| vector payload | 1.5 KB | 0.5 KB | 0.5 KB |
| HNSW | 2.0 KB | 0.7 KB | 0 |
| chunk text + tsvector + GIN | 2.4 KB | 0 | 0 |
| `papers` row + search GIN | 1.6 KB | ~2.1 KB | ~2.1 KB |
| **total** | **7.9 KB** | **~3.5 KB** | **~2.8 KB** |

Budget: stay at or under 400 MB so VACUUM, index builds and the nightly job have
room. That is roughly 110k papers with HNSW, 140k without by the estimate above, which the
measurement below corrects to about 85k; the loader quota is 7.5k per year (~82k). The nightly job (`ingestion.fetch_recent`)
evicts beyond `CORPUS_PAPER_BUDGET` and fails the workflow above 400 MB.

**Measured after the reload (2026-12-03):** the estimate above was wrong. `papers` is
the cost, not the vectors: the stored `search_tsv` column lives in TOAST (about 158 MB
of the table) and its GIN index adds 53 MB, so a paper costs about 3.5 KB in `papers`
plus 0.7 KB in `chunks`, roughly 4.3 KB, not 2.8 KB. At 10k per year the 109,016 papers
loaded to 407.9 MB before any vector, which would have reached about 485 MB. The load
was redone at 7,500 per year.

| Object | Size |
| --- | --- |
| Database total | **372.3 MB** at reload (82,655 papers, 82,655 chunks, no HNSW); 373.5 MB after the first nightly run, below |
| `papers` (heap + TOAST + indexes) | 295.4 MB |
| `chunks` | 54.7 MB (733 bytes per row) |
| LangGraph checkpoints | 11 MB at reload; the nightly job now prunes threads older than 7 days |
| Vector leg, exact scan, `LIMIT 24` | median 47 ms warm (267 ms on the first, cold call) |

The vector leg is under the 100 ms line, so HNSW stays unbuilt. Headroom to the 400 MB
ceiling is 27.7 MB, to the 512 MB cap 139.7 MB. That is room for roughly 6,000 more
papers, so keep `CORPUS_PAPER_BUDGET` at 85,000 and do not raise the per-year quota
without dropping the stored `search_tsv` column (an expression GIN index would cut
about 1.4 KB per paper, at the cost of changing the search SQL).

**After the first manual nightly run (2026-12-05, Actions run 47510314468):** the
database measured **373.5 MB** at 82,692 papers, so headroom to the 400 MB ceiling is
26.5 MB. The run fetched 0 new papers (arXiv had none in the window), so it exercised
the retention step and not eviction: it pruned 8,030 `checkpoint_writes`, 2,602
`checkpoint_blobs`, 1,049 `checkpoints` and 52 `query_audit_log` rows. Largest tables
afterwards: `papers` 295.6 MB, `chunks` 54.7 MB, `checkpoint_writes` 6.2 MB. The
file size did not drop after the prune, because deleted rows are reused rather than
returned to the OS. The graph step logged 159,291 nodes and 374,641 relationships in
Neo4j against the 190,000 / 380,000 write caps in `graph_sync`.
