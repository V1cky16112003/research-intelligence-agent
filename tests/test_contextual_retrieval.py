"""
Tests for hybrid retrieval components:
  - ingestion/embed.py (Chunk.context field + embed_chunks prefix — context is
    always empty now that Stage 2b LLM blurb generation has been removed, but
    embed_chunks must still handle a populated context field for forward
    compatibility with the chunks.context column)
  - db/queries.py (search_similar_chunks_hybrid SQL structure)
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk(content: str, context: str = "") -> "Chunk":  # noqa: F821
    from ingestion.embed import Chunk
    return Chunk(
        doc_id="1234",
        section_title="abstract",
        chunk_index=0,
        content=content,
        token_count=len(content.split()),
        context=context,
    )


# ---------------------------------------------------------------------------
# 2. embed_chunks — context prepended to embedding text
# ---------------------------------------------------------------------------

class _FakeEmbeddings:
    """Mimics the ndarray returned by SentenceTransformer.encode()."""
    def __init__(self, data: list[list[float]]):
        self._data = data
    def tolist(self) -> list[list[float]]:
        return self._data


def test_embed_chunks_uses_context_when_present():
    """When chunk.context is set, the embedded text must start with the blurb."""
    from ingestion.embed import embed_chunks

    mock_model = MagicMock()
    mock_model.encode.return_value = _FakeEmbeddings([[0.1] * 768])

    chunk = _make_chunk(content="We present a new architecture.", context="This paper introduces a transformer.")

    with patch("ingestion.embed.get_model", return_value=mock_model):
        embed_chunks([chunk])

    texts_arg = mock_model.encode.call_args[0][0]
    assert len(texts_arg) == 1
    assert texts_arg[0].startswith("search_document: This paper introduces a transformer.\n\n")
    assert "We present a new architecture." in texts_arg[0]


def test_embed_chunks_no_context_uses_plain_text():
    """When chunk.context is empty, embedding must use the plain content prefix."""
    from ingestion.embed import embed_chunks

    mock_model = MagicMock()
    mock_model.encode.return_value = _FakeEmbeddings([[0.2] * 768])

    chunk = _make_chunk(content="Plain content here.", context="")

    with patch("ingestion.embed.get_model", return_value=mock_model):
        embed_chunks([chunk])

    texts_arg = mock_model.encode.call_args[0][0]
    assert texts_arg[0] == "search_document: Plain content here."


# ---------------------------------------------------------------------------
# 4. _to_tsquery_safe — strips punctuation safely
# ---------------------------------------------------------------------------

def test_to_tsquery_safe_strips_punctuation():
    """_to_tsquery_safe must strip punctuation and return joined words."""
    from db.queries import _to_tsquery_safe

    assert _to_tsquery_safe("attention is all you need!") == "attention is all you need"
    assert _to_tsquery_safe("BERT: pre-training...") == "BERT pretraining"
    assert _to_tsquery_safe("  ") == ""
