import json
import math
import uuid
from enum import Enum
from typing import Any

import pymupdf
import trafilatura
from celery import Task
from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Memory, MemoryLink, MemorySource
from app.db.session import SyncSessionLocal
from app.worker.celery_app import celery_app


class ExtractedMemoryType(str, Enum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class ExtractedMemory(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)
    memory_type: ExtractedMemoryType = ExtractedMemoryType.SEMANTIC
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class ExtractedMemoryEnvelope(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)


def _publish_sse_event(redis_url: str, user_id: str, event: dict[str, Any]) -> None:
    """Push a JSON event to the user-scoped Redis Stream for SSE replay."""
    import redis as redis_sync  # sync redis for Celery workers

    r = redis_sync.from_url(redis_url, decode_responses=True)
    stream_key = f"neo:events:{user_id}"
    r.xadd(stream_key, {"payload": json.dumps(event)}, maxlen=1000, approximate=True)
    r.close()


def _extract_text_content(raw_text: str | None) -> str:
    return (raw_text or "").strip()


def _extract_url_content(raw_uri: str | None) -> str:
    if not raw_uri:
        return ""
    try:
        downloaded = trafilatura.fetch_url(raw_uri)
        if downloaded:
            extracted = trafilatura.extract(downloaded, include_comments=False)
            return (extracted or "").strip()
    except Exception as exc:  # noqa: BLE001
        # URL fetch/parse failure is non-fatal; return empty string for downstream LLM enrichment
        return f"[fetch_error: {exc!s:.200}]"
    return ""


def _extract_pdf_content(storage_path: str, max_pages: int) -> str:
    doc = pymupdf.open(storage_path)
    pages = []
    for idx in range(min(doc.page_count, max_pages)):
        page = doc.load_page(idx)
        page_text = page.get_text("text").strip()
        if len(page_text) >= 50:
            pages.append(page_text)
        else:
            # Scanned page: render at 150 DPI and encode dimensions as placeholder
            pix = page.get_pixmap(dpi=150)
            pages.append(f"[scanned_page:{idx+1}:{pix.width}x{pix.height}]")
    return "\n\n".join(pages)


def _extract_image_content(storage_path: str) -> str:
    with Image.open(storage_path) as img:
        w, h = img.size
    return f"[image:{w}x{h}]"


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def _extract_structured_memories(extracted_text: str) -> list[ExtractedMemory]:
    settings = get_settings()
    if not extracted_text.strip():
        return []

    if settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("sk-placeholder"):
        try:
            client = OpenAI(api_key=settings.OPENAI_API_KEY)
            response = client.chat.completions.create(
                model=settings.PRIMARY_LLM_MODEL,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract durable user memories from the captured text. "
                            "Return JSON with a 'memories' array. Each item has "
                            "'content', 'memory_type' (semantic, episodic, or procedural), "
                            "and 'confidence' from 0 to 1."
                        ),
                    },
                    {"role": "user", "content": extracted_text[:100_000]},
                ],
            )
            content = response.choices[0].message.content
            if content:
                envelope = ExtractedMemoryEnvelope.model_validate(json.loads(content))
                if envelope.memories:
                    return envelope.memories
        except Exception:  # noqa: BLE001
            # Extraction fallback remains deterministic and non-destructive.
            return [
                ExtractedMemory(
                    content=f"{extracted_text[:100_000]}",
                    confidence=0.5,
                )
            ]

    return [
        ExtractedMemory(
            content=extracted_text[:100_000],
            confidence=0.8,
        )
    ]


def _embed_sync(text: str) -> list[float]:
    settings = get_settings()
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    response = client.embeddings.create(
        model=settings.EMBEDDING_MODEL,
        input=text,
        dimensions=settings.EMBEDDING_DIM,
    )
    embedding = response.data[0].embedding
    if len(embedding) != settings.EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected {settings.EMBEDDING_DIM}, got {len(embedding)}"
        )
    return embedding


def _consolidate_extracted_memories(
    session: Session,
    item_id: str,
    user_id: str,
    extracted_memories: list[ExtractedMemory],
    publish: Any,
) -> dict[str, int]:
    settings = get_settings()
    user_uuid = uuid.UUID(user_id)
    item_uuid = uuid.UUID(item_id)
    created = 0
    deduplicated = 0
    conflicts = 0

    existing = session.scalars(
        select(Memory).where(
            Memory.user_id == user_uuid,
            Memory.superseded_by.is_(None),
            Memory.deleted_at.is_(None),
        )
    ).all()

    for extracted in extracted_memories:
        embedding = _embed_sync(extracted.content)
        duplicate = next(
            (
                memory
                for memory in existing
                if _cosine_similarity(memory.embedding, embedding)
                >= settings.DEDUP_SIMILARITY_THRESHOLD
            ),
            None,
        )
        if duplicate is not None:
            deduplicated += 1
            publish(
                "memory.deduplicated",
                memory_id=str(duplicate.id),
                content=extracted.content[:500],
            )
            continue

        memory = Memory(
            user_id=user_uuid,
            memory_type=extracted.memory_type.value,
            content=extracted.content,
            embedding=embedding,
            confidence=extracted.confidence,
            metadata_json={"source_item_id": item_id},
        )
        session.add(memory)
        session.flush()
        session.add(
            MemorySource(
                user_id=user_uuid,
                memory_id=memory.id,
                item_id=item_uuid,
                chunk_index=created,
                excerpt=extracted.content[:2000],
            )
        )
        created += 1

        conflict_matches = [
            candidate
            for candidate in existing
            if settings.CONFLICT_SIMILARITY_THRESHOLD
            <= _cosine_similarity(candidate.embedding, embedding)
            < settings.DEDUP_SIMILARITY_THRESHOLD
        ]
        for candidate in conflict_matches:
            link = MemoryLink(
                user_id=user_uuid,
                source_memory_id=candidate.id,
                target_memory_id=memory.id,
                relation_type="contradicts",
                strength=_cosine_similarity(candidate.embedding, embedding),
            )
            session.merge(link)
            conflicts += 1
            publish(
                "memory.conflict",
                memory_id=str(memory.id),
                conflicting_memory_id=str(candidate.id),
            )

        existing.append(memory)

    session.flush()
    return {"created": created, "deduplicated": deduplicated, "conflicts": conflicts}


@celery_app.task(
    bind=True,
    name="extract_item",
    max_retries=3,
    default_retry_delay=10,
    acks_late=True,
    reject_on_worker_lost=True,
)
def extract_item_task(self: Task, item_id: str, user_id: str) -> dict[str, str]:
    settings = get_settings()
    redis_url = settings.REDIS_URL

    def _publish(event_type: str, **extra: Any) -> None:
        _publish_sse_event(
            redis_url,
            user_id,
            {"event": event_type, "item_id": item_id, "task_id": self.request.id, **extra},
        )

    _publish("capture.started")

    with SyncSessionLocal() as session:
        row = session.execute(
            text(
                "SELECT source_type, raw_text, raw_uri, storage_path, extraction_status "
                "FROM captured_items WHERE id = :id AND user_id = :uid"
            ),
            {"id": item_id, "uid": user_id},
        ).mappings().first()

    if row is None:
        return {"status": "not_found", "item_id": item_id}

    source_type = row.source_type
    try:
        with SyncSessionLocal.begin() as session:
            session.execute(
                text(
                    "UPDATE captured_items SET extraction_status = 'processing', updated_at = now() "
                    "WHERE id = :id AND user_id = :uid"
                ),
                {"id": item_id, "uid": user_id},
            )

        extracted_text: str = ""
        if source_type == "text":
            extracted_text = _extract_text_content(row.raw_text)
        elif source_type == "url":
            extracted_text = _extract_url_content(row.raw_uri)
        elif source_type == "pdf":
            extracted_text = _extract_pdf_content(row.storage_path, settings.MAX_PDF_PAGES)
        elif source_type == "image":
            extracted_text = _extract_image_content(row.storage_path)

        extracted_memories = _extract_structured_memories(extracted_text)
        with SyncSessionLocal.begin() as session:
            consolidation = _consolidate_extracted_memories(
                session,
                item_id,
                user_id,
                extracted_memories,
                _publish,
            )
            session.execute(
                text(
                    "UPDATE captured_items "
                    "SET extraction_status = 'completed', raw_text = :txt, updated_at = now() "
                    "WHERE id = :id AND user_id = :uid"
                ),
                {"id": item_id, "uid": user_id, "txt": extracted_text},
            )

        _publish(
            "capture.done",
            memories_created=consolidation["created"],
            memories_deduplicated=consolidation["deduplicated"],
            conflicts_detected=consolidation["conflicts"],
        )
        return {
            "status": "completed",
            "item_id": item_id,
            "memories_created": str(consolidation["created"]),
        }

    except Exception as exc:  # noqa: BLE001
        # Record failure, publish SSE, then retry (Celery max_retries=3)
        with SyncSessionLocal.begin() as session:
            session.execute(
                text(
                    "UPDATE captured_items "
                    "SET extraction_status = 'failed', error_message = :err, updated_at = now() "
                    "WHERE id = :id AND user_id = :uid"
                ),
                {"id": item_id, "uid": user_id, "err": str(exc)[:1000]},
            )
        _publish("capture.failed", error=str(exc)[:200])
        raise self.retry(exc=exc)
