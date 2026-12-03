import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.db.models import Memory
from app.services import rag


def _make_memory(content: str) -> Memory:
    return Memory(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        memory_type="semantic",
        content=content,
        embedding=[0.1] * 1536,
        confidence=0.9,
        metadata_json={},
    )


def test_rerank_memories_falls_back_when_flashrank_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "_get_flashrank_ranker", lambda _model: None)
    m_low = _make_memory("Unrelated grocery list note")
    m_high = _make_memory("PostgreSQL pgvector HNSW strict_order indexing")

    ordered = rag.rerank_memories("pgvector HNSW", [m_low, m_high], top_k=2)
    assert ordered[0].id == m_high.id
    assert ordered[1].id == m_low.id


def test_rerank_memories_uses_flashrank_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    m0 = _make_memory("First candidate")
    m1 = _make_memory("Second candidate")

    class _FakeRanker:
        def rerank(self, req: object) -> list[dict[str, object]]:
            return [{"id": 1, "score": 0.91}, {"id": 0, "score": 0.22}]

    fake_module = SimpleNamespace(RerankRequest=lambda query, passages: (query, passages))
    monkeypatch.setitem(sys.modules, "flashrank", fake_module)
    monkeypatch.setattr(rag, "_get_flashrank_ranker", lambda _model: _FakeRanker())

    ordered = rag.rerank_memories("candidate query", [m0, m1], top_k=2)
    assert [m.id for m in ordered] == [m1.id, m0.id]
    assert rag.score_retrieval_confidence("candidate query", ordered) == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_corrective_hybrid_search_rewrites_on_low_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "_get_flashrank_ranker", lambda _model: None)
    weak = _make_memory("completely off topic")
    strong = _make_memory("FlashRank reranking improves retrieval precision")

    calls: list[str] = []

    async def fake_hybrid_search(
        db: object,
        user_id: uuid.UUID,
        query: str,
        query_embedding: object,
        limit: int = 10,
        memory_type: str | None = None,
    ) -> list[Memory]:
        calls.append(query)
        if len(calls) == 1:
            weak._rerank_score = 0.05  # type: ignore[attr-defined]
            return [weak]
        strong._rerank_score = 0.85  # type: ignore[attr-defined]
        return [strong]

    monkeypatch.setattr(rag, "hybrid_search", fake_hybrid_search)
    embed_mock = AsyncMock(return_value=[0.2] * 1536)

    results, meta = await rag.corrective_hybrid_search(
        db=AsyncMock(),
        user_id=uuid.uuid4(),
        query="how does FlashRank reranking work",
        query_embedding=[0.1] * 1536,
        embed_fn=embed_mock,
    )
    assert len(calls) == 2
    assert meta["rewritten"] is True
    assert meta["abstained"] is False
    assert results[0].id == strong.id
    embed_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_corrective_hybrid_search_skips_rewrite_when_confident(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "_get_flashrank_ranker", lambda _model: None)
    strong = _make_memory("pgvector HNSW strict_order")
    strong._rerank_score = 0.9  # type: ignore[attr-defined]

    async def fake_hybrid_search(**_kwargs: object) -> list[Memory]:
        return [strong]

    monkeypatch.setattr(rag, "hybrid_search", fake_hybrid_search)
    results, meta = await rag.corrective_hybrid_search(
        db=AsyncMock(),
        user_id=uuid.uuid4(),
        query="pgvector HNSW",
        query_embedding=[0.1] * 1536,
    )
    assert meta["rewritten"] is False
    assert meta["abstained"] is False
    assert results == [strong]


def test_budget_memories_by_tokens_enforces_limit() -> None:
    m1 = _make_memory("a" * 8000)   # ~2000 tokens
    m2 = _make_memory("b" * 8000)   # ~2000 tokens -> exceeds 3500
    kept = rag.budget_memories_by_tokens([m1, m2], max_tokens=3500)
    assert [m.id for m in kept] == [m1.id]
