import logging
import math
import re
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Memory

_logger = logging.getLogger(__name__)


def _id_of(item: Any) -> Any:
    if isinstance(item, dict):
        return item.get("id")
    return getattr(item, "id", item)


def reciprocal_rank_fusion(
    vector_ranked: Sequence[Any],
    fts_ranked: Sequence[Any],
    k: int = 60,
) -> list[tuple[Any, float]]:
    scores: dict[str, float] = {}
    objects: dict[str, Any] = {}
    for rank, item in enumerate(vector_ranked, start=1):
        item_id = _id_of(item)
        key = str(item_id)
        objects[key] = item
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    for rank, item in enumerate(fts_ranked, start=1):
        item_id = _id_of(item)
        key = str(item_id)
        objects[key] = item
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return [(objects[key], score) for key, score in sorted(scores.items(), key=lambda pair: -pair[1])]


def rrf(
    vector_ranked: Sequence[Any],
    fts_ranked: Sequence[Any],
    k: int = 60,
) -> list[tuple[Any, float]]:
    return reciprocal_rank_fusion(vector_ranked, fts_ranked, k)


def merge_rrf(
    vector_ranked: Sequence[Any],
    fts_ranked: Sequence[Any],
    k: int = 60,
) -> list[tuple[Any, float]]:
    return reciprocal_rank_fusion(vector_ranked, fts_ranked, k)


def deduplicate_memories(
    ranked: Iterable[Any],
    threshold: float | None = None,
) -> list[Any]:
    return deduplicate(ranked, threshold)


def detect_conflicts(
    ranked: Iterable[Any],
    threshold: float | None = None,
) -> dict[str, list[str]]:
    return find_conflicts(ranked, threshold)


def cosine_similarity(left: Sequence[Any], right: Sequence[Any]) -> float:
    left_values = _finite_vector(left)
    right_values = _finite_vector(right)
    if (
        left_values is None
        or right_values is None
        or len(left_values) != len(right_values)
    ):
        return 0.0
    dot = sum(a * b for a, b in zip(left_values, right_values))
    left_norm = math.sqrt(sum(a * a for a in left_values))
    right_norm = math.sqrt(sum(b * b for b in right_values))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _finite_vector(values: Any) -> list[float] | None:
    if (
        not isinstance(values, Iterable)
        or isinstance(values, (str, bytes, Mapping))
    ):
        return None
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        return None
    if not vector or not all(math.isfinite(value) for value in vector):
        return None
    return vector


def deduplicate(
    ranked: Iterable[Any],
    threshold: float | None = None,
) -> list[Any]:
    settings = get_settings()
    cutoff = settings.DEDUP_SIMILARITY_THRESHOLD if threshold is None else threshold
    kept: list[Any] = []
    for item in ranked:
        embedding = getattr(item, "embedding", None)
        if embedding is None and isinstance(item, dict):
            embedding = item.get("embedding")
        duplicate = False
        for existing in kept:
            existing_embedding = getattr(existing, "embedding", None)
            if existing_embedding is None and isinstance(existing, dict):
                existing_embedding = existing.get("embedding")
            if (
                embedding is not None
                and existing_embedding is not None
                and cosine_similarity(embedding, existing_embedding) >= cutoff
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return kept


def find_conflicts(
    ranked: Iterable[Any],
    threshold: float | None = None,
) -> dict[str, list[str]]:
    settings = get_settings()
    cutoff = settings.CONFLICT_SIMILARITY_THRESHOLD if threshold is None else threshold
    items = list(ranked)
    conflicts: dict[str, list[str]] = {str(_id_of(item)): [] for item in items}
    for index, left in enumerate(items):
        left_embedding = getattr(left, "embedding", None)
        if left_embedding is None and isinstance(left, dict):
            left_embedding = left.get("embedding")
        for right in items[index + 1 :]:
            right_embedding = getattr(right, "embedding", None)
            if right_embedding is None and isinstance(right, dict):
                right_embedding = right.get("embedding")
            if (
                left_embedding is not None
                and right_embedding is not None
                and cosine_similarity(left_embedding, right_embedding) >= cutoff
            ):
                left_id = str(_id_of(left))
                right_id = str(_id_of(right))
                conflicts[left_id].append(right_id)
                conflicts[right_id].append(left_id)
    return conflicts


async def hybrid_search(
    db: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    query_embedding: Sequence[float] | None,
    limit: int = 10,
    memory_type: str | None = None,
) -> list[Memory]:
    if not query.strip() or limit < 1:
        return []

    settings = get_settings()
    embedding = _finite_vector(query_embedding)
    if embedding is not None and len(embedding) != settings.EMBEDDING_DIM:
        embedding = None

    candidate_limit = max(limit * 5, 50)
    params: dict[str, Any] = {
        "user_id": user_id,
        "candidate_limit": candidate_limit,
    }
    active_filters = [
        "m.user_id = :user_id",
        "m.superseded_by IS NULL",
        "m.deleted_at IS NULL",
    ]
    if memory_type:
        active_filters.append("m.memory_type = :memory_type")
        params["memory_type"] = memory_type

    fts_sql = text(
        f"""
        SELECT m.id
        FROM memories m
        WHERE {' AND '.join(active_filters)}
          AND m.search_vector @@ plainto_tsquery('english', :query)
        ORDER BY ts_rank_cd(m.search_vector, plainto_tsquery('english', :query)) DESC
        LIMIT :candidate_limit
        """
    )
    fts_params = dict(params)
    fts_params["query"] = query.strip()

    vector_ids: list[uuid.UUID] = []
    if embedding is not None:
        vector_params = {
            **params,
            "query_embedding": str(embedding),
        }
        vector_sql = text(
            f"""
            SELECT m.id
            FROM memories m
            WHERE {' AND '.join(active_filters)}
            ORDER BY m.embedding <=> CAST(:query_embedding AS vector)
            LIMIT :candidate_limit
            """
        )
        try:
            await db.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
            vector_rows = (await db.execute(vector_sql, vector_params)).mappings().all()
            vector_ids = [row["id"] for row in vector_rows]
        except SQLAlchemyError as exc:
            await db.rollback()
            _logger.warning(
                "Vector retrieval failed; falling back to full-text search (%s)",
                type(exc).__name__,
            )

    fts_rows = (await db.execute(fts_sql, fts_params)).mappings().all()
    fts_ids = [row["id"] for row in fts_rows]
    memory_ids = list(dict.fromkeys([*vector_ids, *fts_ids]))
    if not memory_ids:
        return []

    result = await db.execute(
        select(Memory).where(
            Memory.user_id == user_id,
            Memory.superseded_by.is_(None),
            Memory.deleted_at.is_(None),
            Memory.id.in_(memory_ids),
        )
    )
    memories = {memory.id: memory for memory in result.scalars().all()}
    vector_memories = [memories[item_id] for item_id in vector_ids if item_id in memories]
    fts_memories = [memories[item_id] for item_id in fts_ids if item_id in memories]
    fused = reciprocal_rank_fusion(vector_memories, fts_memories)
    deduplicated = deduplicate([item for item, _score in fused])
    reranked = rerank_memories(query, deduplicated, top_k=limit)
    return reranked[:limit]


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
        "to", "was", "what", "when", "where", "which", "who", "why", "with",
    }
)
_RANKER_CACHE: dict[str, Any] = {}


def _get_flashrank_ranker(model_name: str) -> Any | None:
    if model_name in _RANKER_CACHE:
        return _RANKER_CACHE[model_name]
    try:
        from flashrank import Ranker  # type: ignore[import-not-found]

        ranker = Ranker(model_name=model_name)
        _RANKER_CACHE[model_name] = ranker
        return ranker
    except Exception as exc:  # noqa: BLE001
        _logger.info("FlashRank unavailable (%s); using lexical fallback", type(exc).__name__)
        _RANKER_CACHE[model_name] = None
        return None


def _tokenize(text_value: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", text_value.lower())
        if tok not in _STOPWORDS and len(tok) > 1
    }


def _lexical_overlap_score(query: str, content: str) -> float:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    d_tokens = _tokenize(content)
    if not d_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


def rerank_memories(
    query: str,
    memories: Sequence[Memory],
    top_k: int | None = None,
) -> list[Memory]:
    """Rerank candidate memories with FlashRank, falling back safely if unavailable."""
    items = list(memories)
    if not items or not query.strip():
        return items[:top_k] if top_k is not None else items

    settings = get_settings()
    if not settings.RERANK_ENABLED:
        return items[:top_k] if top_k is not None else items

    ranker = _get_flashrank_ranker(settings.RERANK_MODEL)
    if ranker is not None:
        try:
            from flashrank import RerankRequest  # type: ignore[import-not-found]

            passages = [{"id": idx, "text": m.content} for idx, m in enumerate(items)]
            ranked_raw = ranker.rerank(RerankRequest(query=query, passages=passages))
            scored: list[Memory] = []
            for entry in ranked_raw:
                idx = int(entry["id"])
                mem = items[idx]
                mem._rerank_score = float(entry.get("score", 0.0))  # type: ignore[attr-defined]
                scored.append(mem)
            return scored[:top_k] if top_k is not None else scored
        except Exception as exc:  # noqa: BLE001
            _logger.warning("FlashRank rerank failed (%s); falling back", type(exc).__name__)

    # Deterministic lexical fallback preserves RRF tie-breaking
    scored_pairs = [
        (idx, _lexical_overlap_score(query, m.content), m)
        for idx, m in enumerate(items)
    ]
    for _idx, score, mem in scored_pairs:
        mem._rerank_score = score  # type: ignore[attr-defined]
    scored_pairs.sort(key=lambda row: (-row[1], row[0]))
    ordered = [row[2] for row in scored_pairs]
    return ordered[:top_k] if top_k is not None else ordered


def score_retrieval_confidence(query: str, memories: Sequence[Memory]) -> float:
    if not memories:
        return 0.0
    top = memories[0]
    cached = getattr(top, "_rerank_score", None)
    if isinstance(cached, (int, float)):
        return float(cached)
    return _lexical_overlap_score(query, top.content)


def rewrite_query_for_crag(query: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9_]+", query)
        if tok.lower() not in _STOPWORDS
    ]
    rewritten = " ".join(tokens).strip()
    return rewritten or query.strip()


def budget_memories_by_tokens(
    memories: Sequence[Memory],
    max_tokens: int = 3500,
) -> list[Memory]:
    """Pack top memories within an approximate 4-chars-per-token budget."""
    kept: list[Memory] = []
    used_tokens = 0
    for mem in memories:
        est_tokens = max(1, len(mem.content) // 4)
        if kept and used_tokens + est_tokens > max_tokens:
            break
        kept.append(mem)
        used_tokens += est_tokens
    return kept


async def corrective_hybrid_search(
    db: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    query_embedding: Sequence[float] | None,
    *,
    limit: int = 10,
    memory_type: str | None = None,
    embed_fn: Callable[[str], Awaitable[Sequence[float]]] | None = None,
    search_fn: Callable[..., Awaitable[list[Memory]]] | None = None,
) -> tuple[list[Memory], dict[str, Any]]:
    """Run hybrid search + rerank, with 1-retry CRAG query rewrite on low confidence."""
    settings = get_settings()
    run_search = search_fn or hybrid_search
    initial = await run_search(
        db=db,
        user_id=user_id,
        query=query,
        query_embedding=query_embedding,
        limit=limit,
        memory_type=memory_type,
    )
    confidence = score_retrieval_confidence(query, initial)
    if initial and confidence >= settings.CRAG_MIN_CONFIDENCE:
        return initial, {
            "rewritten": False,
            "rewritten_query": None,
            "confidence": round(confidence, 4),
            "abstained": False,
        }

    rewritten_query = rewrite_query_for_crag(query)
    retry_embedding: Sequence[float] | None = query_embedding
    if rewritten_query != query.strip() and embed_fn is not None:
        try:
            retry_embedding = await embed_fn(rewritten_query)
        except Exception:  # noqa: BLE001
            retry_embedding = None

    retried = await run_search(
        db=db,
        user_id=user_id,
        query=rewritten_query,
        query_embedding=retry_embedding,
        limit=limit,
        memory_type=memory_type,
    )
    merged: list[Memory] = []
    seen_ids: set[uuid.UUID] = set()
    for mem in [*retried, *initial]:
        if mem.id not in seen_ids:
            seen_ids.add(mem.id)
            merged.append(mem)

    final_ranked = rerank_memories(rewritten_query, merged, top_k=limit)
    final_confidence = score_retrieval_confidence(rewritten_query, final_ranked)
    abstained = len(final_ranked) == 0 or final_confidence < settings.CRAG_MIN_CONFIDENCE
    return final_ranked, {
        "rewritten": True,
        "rewritten_query": rewritten_query,
        "confidence": round(final_confidence, 4),
        "abstained": abstained,
    }