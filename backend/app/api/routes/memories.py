import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.db.models import Memory, MemorySource, User
from app.db.session import get_db
from app.schemas.memory import (
    MemoryCreateRequest,
    MemoryProvenance,
    MemoryResponse,
    MemorySearchRequest,
    MemorySearchResponse,
    MemorySourceResponse,
    MemoryType,
    SupersedeMemoryRequest,
    SupersedeMemoryResponse,
)
from app.services.embedder import EmbeddingError, embed_text
from app.services.rag import find_conflicts, hybrid_search

router = APIRouter(prefix="/api/memories", tags=["memories"])
_logger = logging.getLogger(__name__)


def _extract_provenance(
    metadata: dict[str, object] | None,
    sources: list[MemorySource] | None = None,
) -> MemoryProvenance:
    meta = metadata or {}
    raw_item_id = meta.get("source_item_id")
    source_item_id: uuid.UUID | None = None
    if isinstance(raw_item_id, str):
        try:
            source_item_id = uuid.UUID(raw_item_id)
        except ValueError:
            source_item_id = None
    elif isinstance(raw_item_id, uuid.UUID):
        source_item_id = raw_item_id
    if source_item_id is None and sources:
        source_item_id = sources[0].item_id

    raw_thread_id = meta.get("agent_thread_id")
    agent_thread_id = raw_thread_id if isinstance(raw_thread_id, str) else None

    raw_type = meta.get("source_type")
    source_type: Literal["capture", "agent", "manual"]
    if raw_type == "capture":
        source_type = "capture"
    elif raw_type == "agent":
        source_type = "agent"
    elif raw_type == "manual":
        source_type = "manual"
    elif source_item_id is not None or sources:
        source_type = "capture"
    elif agent_thread_id is not None:
        source_type = "agent"
    else:
        source_type = "manual"

    return MemoryProvenance(
        source_type=source_type,
        source_item_id=source_item_id,
        agent_thread_id=agent_thread_id,
    )


async def _load_sources_map(
    db: AsyncSession,
    user_id: uuid.UUID,
    memory_ids: list[uuid.UUID],
) -> dict[uuid.UUID, list[MemorySource]]:
    if not memory_ids:
        return {}
    rows = (
        await db.execute(
            select(MemorySource).where(
                MemorySource.user_id == user_id,
                MemorySource.memory_id.in_(memory_ids),
            )
        )
    ).scalars().all()
    grouped: dict[uuid.UUID, list[MemorySource]] = {}
    for row in rows:
        grouped.setdefault(row.memory_id, []).append(row)
    return grouped


def _serialize_memory(
    memory: Memory,
    conflicts: list[uuid.UUID] | None = None,
    sources: list[MemorySource] | None = None,
) -> MemoryResponse:
    source_rows = sources or []
    return MemoryResponse(
        id=memory.id,
        user_id=memory.user_id,
        memory_type=MemoryType(memory.memory_type),
        content=memory.content,
        valid_from=memory.valid_from,
        superseded_by=memory.superseded_by,
        confidence=memory.confidence,
        metadata=memory.metadata_json,
        deleted_at=memory.deleted_at,
        created_at=memory.created_at,
        conflicts=conflicts or [],
        sources=[
            MemorySourceResponse(
                id=src.id,
                item_id=src.item_id,
                page_number=src.page_number,
                chunk_index=src.chunk_index,
                excerpt=src.excerpt,
            )
            for src in source_rows
        ],
        provenance=_extract_provenance(memory.metadata_json, source_rows),
    )


@router.post("", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED)
async def create_memory(
    body: MemoryCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MemoryResponse:
    try:
        embedding = await embed_text(body.content)
    except EmbeddingError as exc:
        raise HTTPException(
            status_code=503,
            detail="embedding_unavailable",
        ) from exc
    metadata = dict(body.metadata)
    metadata.setdefault("source_type", "manual")
    memory_values: dict[str, Any] = {
        "user_id": current_user.id,
        "memory_type": body.memory_type.value,
        "content": body.content,
        "embedding": embedding,
        "confidence": body.confidence,
        "metadata_json": metadata,
    }
    if body.valid_from is not None:
        memory_values["valid_from"] = body.valid_from
    memory = Memory(**memory_values)
    db.add(memory)
    await db.commit()
    await db.refresh(memory)
    return _serialize_memory(memory)


@router.post("/search", response_model=MemorySearchResponse)
async def search_memories(
    body: MemorySearchRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MemorySearchResponse:
    try:
        embedding = await embed_text(body.query)
    except EmbeddingError as exc:
        _logger.warning(
            "Memory query embedding unavailable; using full-text retrieval (%s)",
            type(exc).__name__,
        )
        embedding = None
    memories = await hybrid_search(
        db=db,
        user_id=current_user.id,
        query=body.query,
        query_embedding=embedding,
        limit=body.limit,
        memory_type=body.memory_type.value if body.memory_type else None,
    )
    conflict_map = find_conflicts(memories)
    sources_map = await _load_sources_map(
        db, current_user.id, [memory.id for memory in memories]
    )
    return MemorySearchResponse(
        query=body.query,
        results=[
            _serialize_memory(
                memory,
                conflicts=[
                    uuid.UUID(conflict_id)
                    for conflict_id in conflict_map.get(str(memory.id), [])
                ],
                sources=sources_map.get(memory.id, []),
            )
            for memory in memories
        ],
    )


@router.get("", response_model=list[MemoryResponse])
async def list_memories(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[MemoryResponse]:
    result = await db.execute(
        select(Memory)
        .where(
            Memory.user_id == current_user.id,
            Memory.superseded_by.is_(None),
            Memory.deleted_at.is_(None),
        )
        .order_by(Memory.created_at.desc())
    )
    memories = list(result.scalars().all())
    sources_map = await _load_sources_map(
        db, current_user.id, [memory.id for memory in memories]
    )
    return [
        _serialize_memory(memory, sources=sources_map.get(memory.id, []))
        for memory in memories
    ]


@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(
    memory_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> MemoryResponse:
    result = await db.execute(
        select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == current_user.id,
            Memory.deleted_at.is_(None),
        )
    )
    memory = result.scalar_one_or_none()
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    sources_map = await _load_sources_map(db, current_user.id, [memory.id])
    return _serialize_memory(memory, sources=sources_map.get(memory.id, []))


@router.delete("/{memory_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    memory_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(
        select(Memory).where(
            Memory.id == memory_id,
            Memory.user_id == current_user.id,
            Memory.deleted_at.is_(None),
        )
    )
    memory = result.scalar_one_or_none()
    if memory is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    memory.deleted_at = datetime.now(UTC)
    await db.commit()


@router.post("/{memory_id}/supersede", response_model=SupersedeMemoryResponse)
async def supersede_memory(
    memory_id: uuid.UUID,
    body: SupersedeMemoryRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> SupersedeMemoryResponse:
    source = (
        await db.execute(
            select(Memory).where(
                Memory.id == memory_id,
                Memory.user_id == current_user.id,
                Memory.deleted_at.is_(None),
            ).with_for_update()
        )
    ).scalar_one_or_none()
    if source is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    if source.superseded_by is not None:
        raise HTTPException(status_code=409, detail="Memory is already superseded")

    replacement = (
        await db.execute(
            select(Memory).where(
                Memory.id == body.replacement_memory_id,
                Memory.user_id == current_user.id,
                Memory.deleted_at.is_(None),
                Memory.superseded_by.is_(None),
            )
        )
    ).scalar_one_or_none()
    if replacement is None:
        raise HTTPException(status_code=404, detail="Replacement memory not found")
    if replacement.id == source.id:
        raise HTTPException(status_code=422, detail="A memory cannot supersede itself")

    source.superseded_by = replacement.id
    await db.commit()
    return SupersedeMemoryResponse(
        superseded_memory_id=source.id,
        replacement_memory_id=replacement.id,
    )