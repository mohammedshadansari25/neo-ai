import base64
import io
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
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError
from app.db.models import CapturedItem, Memory, MemoryLink, MemorySource
from app.db.session import SyncSessionLocal
from app.services.embedder import embedding_breaker
from app.services.proactive import evaluate_post_capture_triggers
from app.worker.celery_app import celery_app

_extraction_llm_breaker = CircuitBreaker(
    name="extraction-llm",
    failure_threshold=5,
    reset_timeout_seconds=30.0,
)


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


def _ocr_page_image(png_bytes: bytes, page_num: int, width: int, height: int) -> str:
    settings = get_settings()
    placeholder = f"[scanned_page:{page_num}:{width}x{height}]"
    if not settings.OPENAI_API_KEY or settings.OPENAI_API_KEY.startswith("sk-placeholder"):
        return placeholder

    b64 = base64.b64encode(png_bytes).decode("ascii")
    try:
        _extraction_llm_breaker.allow_request()
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=settings.VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extract all readable text from this scanned document page verbatim.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        )
        _extraction_llm_breaker.record_success()
        ocr_text = (response.choices[0].message.content or "").strip()
        return ocr_text or placeholder
    except CircuitBreakerOpenError:
        return placeholder
    except Exception:  # noqa: BLE001
        _extraction_llm_breaker.record_failure()
        return placeholder


def _extract_pdf_content(storage_path: str, max_pages: int) -> str:
    doc = pymupdf.open(storage_path)
    pages = []
    for idx in range(min(doc.page_count, max_pages)):
        page = doc.load_page(idx)
        raw_page_text = page.get_text("text")
        page_text = raw_page_text.strip() if isinstance(raw_page_text, str) else ""
        if len(page_text) >= 50:
            pages.append(page_text)
        else:
            # Scanned page: render at 150 DPI via Pillow and run Vision OCR fallback
            pix = page.get_pixmap(dpi=150)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            pages.append(_ocr_page_image(buf.getvalue(), idx + 1, pix.width, pix.height))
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
            _extraction_llm_breaker.allow_request()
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
            _extraction_llm_breaker.record_success()
            content = response.choices[0].message.content
            if content:
                try:
                    envelope = ExtractedMemoryEnvelope.model_validate(json.loads(content))
                except (ValidationError, json.JSONDecodeError) as val_exc:
                    # 1-shot Pydantic validation self-repair
                    repair_resp = client.chat.completions.create(
                        model=settings.PRIMARY_LLM_MODEL,
                        response_format={"type": "json_object"},
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Fix the JSON to match {\"memories\": [{\"content\": str, "
                                    "\"memory_type\": \"semantic\"|\"episodic\"|\"procedural\", "
                                    "\"confidence\": float}]}. Error: "
                                    f"{val_exc!s:.300}"
                                ),
                            },
                            {"role": "user", "content": content[:20_000]},
                        ],
                    )
                    repaired_raw = repair_resp.choices[0].message.content or "{}"
                    envelope = ExtractedMemoryEnvelope.model_validate(json.loads(repaired_raw))
                if envelope.memories:
                    return envelope.memories
        except CircuitBreakerOpenError:
            return [
                ExtractedMemory(
                    content=f"{extracted_text[:100_000]}",
                    confidence=0.5,
                )
            ]
        except Exception:  # noqa: BLE001
            _extraction_llm_breaker.record_failure()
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
    embedding_breaker.allow_request()
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    try:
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
    except Exception:
        embedding_breaker.record_failure()
        raise
    embedding_breaker.record_success()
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

    owned_item_id = session.scalar(
        select(CapturedItem.id).where(
            CapturedItem.id == item_uuid,
            CapturedItem.user_id == user_uuid,
        )
    )
    if owned_item_id is None:
        raise ValueError("Captured item not found for user")

    source_memories = session.scalars(
        select(Memory)
        .join(MemorySource, Memory.id == MemorySource.memory_id)
        .where(
            MemorySource.user_id == user_uuid,
            MemorySource.item_id == item_uuid,
            Memory.user_id == user_uuid,
        )
    ).all()
    source_memory_by_content = {
        memory.content: memory for memory in source_memories
    }

    existing = list(
        session.scalars(
            select(Memory).where(
                Memory.user_id == user_uuid,
                Memory.superseded_by.is_(None),
                Memory.deleted_at.is_(None),
            )
        )
    )

    for chunk_index, extracted in enumerate(extracted_memories):
        source_memory = source_memory_by_content.get(extracted.content)
        if source_memory is not None:
            deduplicated += 1
            publish(
                "memory.deduplicated",
                memory_id=str(source_memory.id),
                content=extracted.content[:500],
            )
            continue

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

        memory_id = uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"neo-ai-capture-memory:{user_uuid}:{item_uuid}:{chunk_index}",
        )
        inserted_memory_id = session.execute(
            pg_insert(Memory)
            .values(
                id=memory_id,
                user_id=user_uuid,
                memory_type=extracted.memory_type.value,
                content=extracted.content,
                embedding=embedding,
                confidence=extracted.confidence,
                metadata_json={"source_type": "capture", "source_item_id": item_id},
            )
            .on_conflict_do_nothing(index_elements=[Memory.id])
            .returning(Memory.id)
        ).scalar_one_or_none()
        if inserted_memory_id is None:
            deduplicated += 1
            publish(
                "memory.deduplicated",
                memory_id=str(memory_id),
                content=extracted.content[:500],
            )
            continue

        memory = session.scalar(
            select(Memory).where(
                Memory.id == memory_id,
                Memory.user_id == user_uuid,
            )
        )
        if memory is None:
            raise RuntimeError("Inserted memory could not be loaded")
        session.execute(
            pg_insert(MemorySource)
            .values(
                user_id=user_uuid,
                memory_id=memory.id,
                item_id=item_uuid,
                chunk_index=chunk_index,
                excerpt=extracted.content[:2000],
            )
            .on_conflict_do_nothing()
        )
        source_memory_by_content[extracted.content] = memory
        created += 1

        conflict_matches = [
            candidate
            for candidate in existing
            if settings.CONFLICT_SIMILARITY_THRESHOLD
            <= _cosine_similarity(candidate.embedding, embedding)
            < settings.DEDUP_SIMILARITY_THRESHOLD
        ]
        for candidate in conflict_matches:
            inserted_link_id = session.execute(
                pg_insert(MemoryLink)
                .values(
                    user_id=user_uuid,
                    source_memory_id=candidate.id,
                    target_memory_id=memory.id,
                    relation_type="contradicts",
                    strength=_cosine_similarity(candidate.embedding, embedding),
                )
                .on_conflict_do_nothing()
                .returning(MemoryLink.id)
            ).scalar_one_or_none()
            if inserted_link_id is not None:
                conflicts += 1
                publish(
                    "memory.conflict",
                    memory_id=str(memory.id),
                    conflicting_memory_id=str(candidate.id),
                )

        existing.append(memory)

    session.flush()
    return {"created": created, "deduplicated": deduplicated, "conflicts": conflicts}


def _parse_extraction_cache(payload: Any) -> tuple[str, list[ExtractedMemory]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
        raise TypeError("Stored extraction payload is invalid")
    envelope = ExtractedMemoryEnvelope.model_validate(
        {"memories": payload.get("memories", [])}
    )
    return payload["text"], envelope.memories


@celery_app.task(
    bind=True,
    name="extract_item",
    max_retries=3,
    default_retry_delay=5,
    acks_late=True,
    reject_on_worker_lost=True,
)
def extract_item_task(self: Task, item_id: str, user_id: str) -> dict[str, str]:
    settings = get_settings()
    redis_url = settings.REDIS_URL
    item_uuid = uuid.UUID(item_id)
    user_uuid = uuid.UUID(user_id)

    def _publish(event_type: str, **extra: Any) -> None:
        _publish_sse_event(
            redis_url,
            user_id,
            {"event": event_type, "item_id": item_id, "task_id": self.request.id, **extra},
        )

    try:
        with SyncSessionLocal.begin() as session:
            item = session.scalar(
                select(CapturedItem)
                .where(
                    CapturedItem.id == item_uuid,
                    CapturedItem.user_id == user_uuid,
                )
                .with_for_update()
            )
            if item is None:
                return {"status": "not_found", "item_id": item_id}
            if item.extraction_status == "completed":
                return {
                    "status": "completed",
                    "item_id": item_id,
                    "memories_created": "0",
                }

            item.extraction_status = "processing"
            item.error_message = None
            source_type = item.source_type
            raw_text = item.raw_text
            raw_uri = item.raw_uri
            storage_path = item.storage_path
            extraction_cache = item.extracted_json

        _publish("capture.started")

        if extraction_cache is not None:
            extracted_text, extracted_memories = _parse_extraction_cache(
                extraction_cache
            )
        else:
            if source_type == "text":
                extracted_text = _extract_text_content(raw_text)
            elif source_type == "url":
                extracted_text = _extract_url_content(raw_uri)
            elif source_type == "pdf":
                if not storage_path:
                    raise ValueError("Captured PDF has no storage path")
                extracted_text = _extract_pdf_content(
                    storage_path,
                    settings.MAX_PDF_PAGES,
                )
            elif source_type == "image":
                if not storage_path:
                    raise ValueError("Captured image has no storage path")
                extracted_text = _extract_image_content(storage_path)
            else:
                raise ValueError(f"Unsupported capture source type: {source_type}")

            extracted_memories = _extract_structured_memories(extracted_text)
            proposed_cache: dict[str, Any] = {
                "text": extracted_text,
                "memories": [
                    memory.model_dump(mode="json") for memory in extracted_memories
                ],
            }
            with SyncSessionLocal.begin() as session:
                item = session.scalar(
                    select(CapturedItem)
                    .where(
                        CapturedItem.id == item_uuid,
                        CapturedItem.user_id == user_uuid,
                    )
                    .with_for_update()
                )
                if item is None:
                    return {"status": "not_found", "item_id": item_id}
                if item.extracted_json is None:
                    item.extracted_json = proposed_cache
                extraction_cache = item.extracted_json

            extracted_text, extracted_memories = _parse_extraction_cache(
                extraction_cache
            )

        min_confidence = min((m.confidence for m in extracted_memories), default=0.8)
        if min_confidence < 0.75:
            with SyncSessionLocal.begin() as session:
                item = session.scalar(
                    select(CapturedItem)
                    .where(
                        CapturedItem.id == item_uuid,
                        CapturedItem.user_id == user_uuid,
                    )
                    .with_for_update()
                )
                if item is None:
                    return {"status": "not_found", "item_id": item_id}
                item.extraction_status = "needs_review"
                item.confidence_score = min_confidence
                item.raw_text = extracted_text
                item.error_message = None
            _publish("capture.needs_review", confidence_score=min_confidence)
            return {
                "status": "needs_review",
                "item_id": item_id,
                "memories_created": "0",
            }

        with SyncSessionLocal.begin() as session:
            item = session.scalar(
                select(CapturedItem)
                .where(
                    CapturedItem.id == item_uuid,
                    CapturedItem.user_id == user_uuid,
                )
                .with_for_update()
            )
            if item is None:
                return {"status": "not_found", "item_id": item_id}
            if item.extraction_status == "completed":
                return {
                    "status": "completed",
                    "item_id": item_id,
                    "memories_created": "0",
                }

            consolidation = _consolidate_extracted_memories(
                session,
                item_id,
                user_id,
                extracted_memories,
                _publish,
            )
            evaluate_post_capture_triggers(
                session,
                item_id=item_id,
                user_id=user_id,
                memories=extracted_memories,
                publish=_publish,
            )
            item.extraction_status = "completed"
            item.confidence_score = min_confidence
            item.raw_text = extracted_text
            item.error_message = None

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

    except Exception as exc:
        retry_count = int(getattr(self.request, "retries", 0))
        max_retries = self.max_retries if self.max_retries is not None else 3
        retries_exhausted = retry_count >= max_retries
        error_message = f"{type(exc).__name__}: {exc}"[:1000]
        with SyncSessionLocal.begin() as session:
            item = session.scalar(
                select(CapturedItem)
                .where(
                    CapturedItem.id == item_uuid,
                    CapturedItem.user_id == user_uuid,
                )
                .with_for_update()
            )
            if item is not None and item.extraction_status != "completed":
                item.extraction_status = (
                    "failed" if retries_exhausted else "queued"
                )
                item.error_message = error_message

        if retries_exhausted:
            _publish("capture.failed", error=error_message[:200])
            raise

        countdown = min(5 * (2**retry_count), 60)
        raise self.retry(exc=exc, countdown=countdown)
