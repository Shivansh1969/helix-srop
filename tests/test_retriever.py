"""
Unit test for RAG retrieval.

Hits the real Chroma collection. If the corpus hasn't been ingested
(`uv run python -m app.rag.ingest --path docs/`), the test skips cleanly so
`pytest -q` from a fresh clone doesn't false-fail.
"""
import pytest

from app.agents.tools.search_docs import search_docs
from app.rag.store import get_collection


def _has_ingested_corpus() -> bool:
    try:
        return get_collection().count() > 0
    except Exception:
        return False


@pytest.mark.skipif(
    not _has_ingested_corpus(),
    reason="Chroma collection empty — run `uv run python -m app.rag.ingest --path docs/`",
)
async def test_search_docs_returns_chunks_with_valid_scores():
    """Per assignment 3.5: chunk IDs returned, scores in [0, 1]."""
    results = await search_docs("how do I rotate a deploy key", k=3)

    assert len(results) > 0, "Expected at least one chunk for a known-good query"
    assert all(r.chunk_id for r in results), "Every result must have a chunk_id"
    assert all(isinstance(r.chunk_id, str) for r in results)
    assert all(0.0 <= r.score <= 1.0 for r in results), (
        f"Scores out of range: {[r.score for r in results]}"
    )
    # Top hit should be from the deploy-keys doc — sanity-check semantic match.
    top = results[0]
    assert "deploy" in top.content.lower() or "key" in top.content.lower()


@pytest.mark.skipif(
    not _has_ingested_corpus(),
    reason="Chroma collection empty — run ingest first",
)
async def test_search_docs_respects_k():
    results = await search_docs("billing plans", k=2)
    assert len(results) <= 2
