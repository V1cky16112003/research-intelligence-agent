-- Migration 004: corpus v2 — 256-dim Matryoshka embeddings, no duplicated text.
--
-- Run on an EMPTY chunks/papers (after ingestion/reset_corpus.py --apply).
-- On a populated database the type change would rewrite every row.
--
--   * chunks.embedding: halfvec(768) -> halfvec(256). nomic-embed-text-v2-moe is
--     Matryoshka-trained; the first 256 dims re-normalised lose ~1-2 benchmark
--     points and cut vector storage ~3x. At 256 dims a halfvec row is under the
--     2 KB TOAST threshold, so the vector lives inline.
--   * chunks.content / context / content_tsv dropped: one chunk per abstract meant
--     `content` was a byte-for-byte copy of papers.abstract.
--   * papers.search_tsv: BM25 now indexes title + abstract on papers.
--   * papers.citation_count: Semantic Scholar count used to pick the corpus.
--
-- HNSW is deliberately NOT created here. Build it (D8) only if the measured exact
-- scan is over 100 ms — see docs/storage.md.
DROP INDEX IF EXISTS chunks_embedding_hnsw;
DROP INDEX IF EXISTS chunks_content_tsv_gin;
ALTER TABLE chunks DROP COLUMN IF EXISTS content_tsv;
ALTER TABLE chunks DROP COLUMN IF EXISTS content;
ALTER TABLE chunks DROP COLUMN IF EXISTS context;
ALTER TABLE chunks ALTER COLUMN embedding TYPE halfvec(256) USING embedding::halfvec(256);
ALTER TABLE papers ADD COLUMN IF NOT EXISTS citation_count INTEGER;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS search_tsv TSVECTOR
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(title, '') || ' ' || coalesce(abstract, ''))) STORED;
CREATE INDEX IF NOT EXISTS papers_search_tsv_gin ON papers USING gin(search_tsv);
CREATE INDEX IF NOT EXISTS papers_citation_count_idx ON papers (citation_count DESC NULLS LAST);
VACUUM (ANALYZE) chunks;
VACUUM (ANALYZE) papers;
