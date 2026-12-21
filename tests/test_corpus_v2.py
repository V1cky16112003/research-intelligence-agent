"""Corpus v2: sampling rules, Matryoshka truncation, title prefix, arXiv Atom parsing,
loader quota selection, and the nightly/arxiv_search plumbing."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from ingestion.sampling import (
    HASH_MOD,
    citation_keep,
    hash_bucket,
    hash_keep,
    hash_threshold,
    load_citation_cutoffs,
)

# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def test_hash_bucket_is_stable_and_bounded():
    assert hash_bucket("2106.09685") == hash_bucket("2106.09685")
    assert 0 <= hash_bucket("2106.09685") < HASH_MOD
    assert hash_bucket("2106.09685") != hash_bucket("2106.09686")


def test_hash_threshold_sizes_sample():
    # 10k of 95k -> ~10.5% of buckets
    assert hash_threshold(10_000, 95_000) == 1053
    assert hash_threshold(10, 5) == HASH_MOD          # quota > population keeps all
    assert hash_threshold(10, 0) == HASH_MOD


def test_hash_keep_is_roughly_uniform():
    ids = [f"25{m:02d}.{i:05d}" for m in range(1, 13) for i in range(500)]
    kept = sum(hash_keep(i, 1000) for i in ids)
    assert 0.08 * len(ids) < kept < 0.12 * len(ids)   # ~10% +/- 2 points


def test_citation_cutoffs_and_tie_breaking(tmp_path: Path):
    f = tmp_path / "citations.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["arxiv_id", "year", "citation_count"])
        # 2020: counts 100, 50, 50, 50, 1 with quota 2 -> cutoff 50, one of three ties kept
        for i, n in enumerate([100, 50, 50, 50, 1]):
            w.writerow([f"2001.0000{i}", 2020, n])
        # 2021: only one paper, quota 2 -> keep all
        w.writerow(["2101.00001", 2021, 7])
    counts, cutoffs = load_citation_cutoffs(f, per_year=2)
    assert counts["2001.00000"] == 100
    cutoff, tie = cutoffs[2020]
    assert cutoff == 50
    assert tie == hash_threshold(1, 3)
    assert cutoffs[2021] == (0, HASH_MOD)
    assert citation_keep("2001.00000", 100, cutoff, tie) is True
    assert citation_keep("2001.00004", 1, cutoff, tie) is False
    kept_ties = sum(citation_keep(f"2001.0000{i}", 50, cutoff, tie) for i in (1, 2, 3))
    assert kept_ties <= 3  # hash decides; sized to ~1


# ---------------------------------------------------------------------------
# embed: Matryoshka + title prefix
# ---------------------------------------------------------------------------


def test_truncate_embedding_slices_and_renormalises():
    from ingestion.embed import EMBED_DIM, truncate_embedding

    vec = [1.0] * 768
    out = truncate_embedding(vec)
    assert len(out) == EMBED_DIM == 256
    assert abs(sum(x * x for x in out) - 1.0) < 1e-9


def test_embed_query_returns_embed_dim():
    from ingestion.embed import EMBED_DIM, embed_query

    model = MagicMock()
    model.encode.return_value = [SimpleNamespace(tolist=lambda: [0.5] * 768)]
    with patch("ingestion.embed.get_model", return_value=model):
        assert len(embed_query("hello")) == EMBED_DIM


def test_document_text_puts_title_first():
    from ingestion.embed import document_text

    assert document_text("  A Title ", "An abstract.") == "A Title\n\nAn abstract."
    assert document_text("", "Only abstract.") == "Only abstract."


def test_abstract_is_one_chunk():
    from ingestion.embed import chunk_text

    abstract = "word " * 350  # ~1750 chars, arXiv's ceiling is 1920
    assert len(chunk_text(abstract, doc_id="x")) == 1


# ---------------------------------------------------------------------------
# arXiv Atom parsing
# ---------------------------------------------------------------------------

_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <updated>2021-10-16T18:40:15Z</updated>
    <published>2021-06-17T17:37:18Z</published>
    <title>LoRA: Low-Rank Adaptation of
  Large Language Models</title>
    <summary>An important paradigm of natural language processing consists of
  large-scale pre-training.</summary>
    <author><name>Edward J. Hu</name></author>
    <author><name>Yelong Shen</name></author>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>"""


def test_parse_atom_maps_to_loader_shape():
    from ingestion.arxiv_api import parse_atom

    (p,) = parse_atom(_ATOM)
    assert p["arxiv_id"] == "2106.09685"
    assert p["title"] == "LoRA: Low-Rank Adaptation of Large Language Models"
    assert p["authors"] == ["Edward J. Hu", "Yelong Shen"]
    assert p["categories"] == ["cs.CL", "cs.AI"]
    assert p["published_at"] == datetime(2021, 6, 17, 17, 37, 18, tzinfo=timezone.utc)
    assert p["updated_at"].year == 2021 and p["updated_at"].month == 10
    assert p["abstract"].startswith("An important paradigm")


def test_submitted_window_query_syntax():
    from ingestion.arxiv_api import submitted_window

    q = submitted_window(["cs.LG", "cs.AI"], datetime(2026, 11, 12, tzinfo=timezone.utc),
                         datetime(2026, 11, 13, 6, 30, tzinfo=timezone.utc))
    assert q == "(cat:cs.LG OR cat:cs.AI) AND submittedDate:[202611120000 TO 202611130630]"


# ---------------------------------------------------------------------------
# loader selector
# ---------------------------------------------------------------------------


def _rec(arxiv_id: str, created: str, cats: str = "cs.LG") -> str:
    return json.dumps({
        "id": arxiv_id, "title": "t", "abstract": "a", "categories": cats,
        "versions": [{"version": "v1", "created": created}], "update_date": "2026-01-01",
    })


def test_loader_selector_applies_citation_and_hash_rules(tmp_path: Path):
    from ingestion.loader import build_selector, iter_records

    snap = tmp_path / "snap.json"
    snap.write_text("\n".join([
        _rec("2001.00001", "Wed, 1 Jan 2020 00:00:00 GMT"),
        _rec("2001.00002", "Wed, 1 Jan 2020 00:00:00 GMT"),
        _rec("2501.00001", "Wed, 1 Jan 2025 00:00:00 GMT"),
        _rec("2501.00002", "Wed, 1 Jan 2025 00:00:00 GMT", cats="math.CO"),  # filtered by category
        _rec("1501.00001", "Thu, 1 Jan 2015 00:00:00 GMT"),                  # below min-year
    ]) + "\n")
    cites = tmp_path / "c.csv"
    cites.write_text("arxiv_id,year,citation_count\n2001.00001,2020,500\n2001.00002,2020,3\n")

    args = SimpleNamespace(per_year=1, rank_file=str(cites), hash_from_year=2025, min_year=2016, only_year=None)
    keep = build_selector(args, snap, {"cs.LG"})
    papers = list(iter_records(snap, {"cs.LG"}))
    assert [p["arxiv_id"] for p in papers] == ["2001.00001", "2001.00002", "2501.00001", "1501.00001"]

    kept = [p["arxiv_id"] for p in papers if keep(p)]
    assert "2001.00001" in kept and "2001.00002" not in kept     # top-1 by citations
    assert "1501.00001" not in kept                              # min-year
    assert "2501.00001" in kept                                  # 1 of 1 in a hash year: threshold = HASH_MOD
    assert next(p for p in papers if p["arxiv_id"] == "2001.00001")["citation_count"] == 500


def test_loader_without_quota_has_no_selector():
    from ingestion.loader import build_selector

    assert build_selector(SimpleNamespace(per_year=None), Path("/nonexistent"), None) is None


# ---------------------------------------------------------------------------
# arxiv_search tool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_arxiv_search_tool_routes_id_and_words():
    from agent.tools import TOOL_DISPATCH

    seen = []

    def fake_query(search, max_results=8, start=0, timeout=30.0):
        seen.append(search)
        return [{"arxiv_id": "2106.09685", "title": "LoRA", "authors": ["A"], "categories": ["cs.CL"],
                 "abstract": "x", "published_at": datetime(2021, 6, 17, tzinfo=timezone.utc)}]

    with patch("ingestion.arxiv_api.query", fake_query):
        data = json.loads(await TOOL_DISPATCH["arxiv_search"]("2106.09685"))
        assert data["count"] == 1 and data["results"][0]["published"] == "2021-06-17"
        data = json.loads(await TOOL_DISPATCH["arxiv_search"]("LoRA low-rank adaptation", max_results=99))
    assert seen == ["id:2106.09685", "all:LoRA AND all:low-rank AND all:adaptation"]


@pytest.mark.asyncio
async def test_arxiv_search_tool_reports_empty_and_errors():
    from agent.tools import TOOL_DISPATCH

    with patch("ingestion.arxiv_api.query", lambda *a, **k: []):
        assert "error" in json.loads(await TOOL_DISPATCH["arxiv_search"]("nothing"))
    with patch("ingestion.arxiv_api.query", side_effect=RuntimeError("down")):
        assert json.loads(await TOOL_DISPATCH["arxiv_search"]("x"))["results"] == []


def test_migration_004_has_no_hnsw_and_drops_text_columns():
    from db.apply_migration import split_statements

    sql = (Path(__file__).parent.parent / "db/migrations/004_corpus_v2.sql").read_text()
    stmts = split_statements(sql)
    assert not any("CREATE INDEX" in s and "hnsw" in s.lower() for s in stmts)
    assert any("DROP COLUMN IF EXISTS content" in s for s in stmts)
    assert any("halfvec(256)" in s for s in stmts)
    assert any("search_tsv" in s and "GENERATED" in s for s in stmts)


def test_arxiv_query_retries_on_429_then_succeeds():
    from ingestion import arxiv_api

    calls = []

    class R:
        def __init__(self, code):
            self.status_code, self.text = code, '<feed xmlns="http://www.w3.org/2005/Atom"/>'

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.status_code)

    codes = iter([429, 503, 200])
    with patch("ingestion.arxiv_api.httpx.get", lambda *a, **k: calls.append(1) or R(next(codes))), \
         patch("ingestion.arxiv_api.time.sleep", lambda s: None):
        assert arxiv_api.query("x", retries=3) == []
    assert len(calls) == 3

    with patch("ingestion.arxiv_api.httpx.get", lambda *a, **k: R(429)), \
         patch("ingestion.arxiv_api.time.sleep", lambda s: None):
        with pytest.raises(RuntimeError):
            arxiv_api.query("x", retries=1)


def test_arxiv_query_retries_on_timeout():
    import httpx

    from ingestion import arxiv_api

    def boom(*a, **k):
        raise httpx.ReadTimeout("slow")

    with patch("ingestion.arxiv_api.httpx.get", boom), \
         patch("ingestion.arxiv_api.time.sleep", lambda s: None):
        with pytest.raises(httpx.ReadTimeout):
            arxiv_api.query("x", retries=2)
