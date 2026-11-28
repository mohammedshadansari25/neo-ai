import uuid

import httpx
import pytest
from sqlalchemy import delete, func, select

from app.db.models import CapturedItem, Memory, MemoryLink, MemorySource, User
from app.db.session import SyncSessionLocal
from app.main import app
from app.worker.extraction import (
    ExtractedMemory,
    ExtractedMemoryType,
    _consolidate_extracted_memories,
)


def _cleanup_emails(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


def test_extraction_consolidation_creates_source_and_memory(monkeypatch):
    user_id = uuid.uuid4()
    item_id = uuid.uuid4()
    email = f"consolidate-{uuid.uuid4().hex}@example.com"
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda _text: [1.0] + [0.0] * 1535,
    )

    with SyncSessionLocal.begin() as session:
        session.execute(
            User.__table__.insert().values(
                id=user_id,
                email=email,
                hashed_password="unused",
            )
        )
        session.execute(
            CapturedItem.__table__.insert().values(
                id=item_id,
                user_id=user_id,
                source_type="text",
                raw_text="Uses PostgreSQL",
                content_hash=uuid.uuid4().hex,
                extraction_status="completed",
            )
        )
        events: list[dict] = []

        result = _consolidate_extracted_memories(
            session,
            str(item_id),
            str(user_id),
            [
                ExtractedMemory(
                    content="Uses PostgreSQL",
                    memory_type=ExtractedMemoryType.SEMANTIC,
                )
            ],
            lambda event, **extra: events.append({"event": event, **extra}),
        )

    assert result["created"] == 1
    assert result["deduplicated"] == 0

    with SyncSessionLocal() as session:
        memory = session.scalars(
            select(Memory).where(Memory.user_id == user_id)
        ).one()
        source = session.scalars(
            select(MemorySource).where(
                MemorySource.user_id == user_id,
                MemorySource.memory_id == memory.id,
                MemorySource.item_id == item_id,
            )
        ).one()
        assert source.excerpt == "Uses PostgreSQL"

    _cleanup_emails([email])


def test_deduplication_skips_duplicate_memory(monkeypatch):
    user_id = uuid.uuid4()
    item_id = uuid.uuid4()
    email = f"dedup-{uuid.uuid4().hex}@example.com"
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda _text: [1.0] + [0.0] * 1535,
    )

    with SyncSessionLocal.begin() as session:
        session.execute(
            User.__table__.insert().values(
                id=user_id,
                email=email,
                hashed_password="unused",
            )
        )
        session.execute(
            CapturedItem.__table__.insert().values(
                id=item_id,
                user_id=user_id,
                source_type="text",
                content_hash=uuid.uuid4().hex,
                extraction_status="completed",
            )
        )
        session.add(
            Memory(
                user_id=user_id,
                memory_type="semantic",
                content="Existing memory",
                embedding=[1.0] + [0.0] * 1535,
                confidence=0.8,
                metadata_json={},
            )
        )
        session.flush()
        events: list[dict] = []
        result = _consolidate_extracted_memories(
            session,
            str(item_id),
            str(user_id),
            [ExtractedMemory(content="Existing memory")],
            lambda event, **extra: events.append({"event": event, **extra}),
        )

    assert result["created"] == 0
    assert result["deduplicated"] == 1
    assert events[0]["event"] == "memory.deduplicated"

    with SyncSessionLocal() as session:
        count = session.scalar(
            select(func.count(Memory.id)).where(Memory.user_id == user_id)
        )
        assert count == 1
    _cleanup_emails([email])


def test_conflict_creates_link_and_emits_event(monkeypatch):
    user_id = uuid.uuid4()
    item_id = uuid.uuid4()
    email = f"conflict-{uuid.uuid4().hex}@example.com"
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda _text: [0.8, 0.6] + [0.0] * 1534,
    )

    with SyncSessionLocal.begin() as session:
        session.execute(
            User.__table__.insert().values(
                id=user_id,
                email=email,
                hashed_password="unused",
            )
        )
        session.execute(
            CapturedItem.__table__.insert().values(
                id=item_id,
                user_id=user_id,
                source_type="text",
                content_hash=uuid.uuid4().hex,
                extraction_status="completed",
            )
        )
        session.add(
            Memory(
                user_id=user_id,
                memory_type="semantic",
                content="Existing semantic memory",
                embedding=[1.0, 0.0] + [0.0] * 1534,
                confidence=0.8,
                metadata_json={},
            )
        )
        session.flush()
        events: list[dict] = []
        result = _consolidate_extracted_memories(
            session,
            str(item_id),
            str(user_id),
            [ExtractedMemory(content="Conflicting semantic memory")],
            lambda event, **extra: events.append({"event": event, **extra}),
        )

    assert result["created"] == 1
    assert result["conflicts"] == 1
    assert events[0]["event"] == "memory.conflict"

    with SyncSessionLocal() as session:
        link = session.scalars(select(MemoryLink).where(MemoryLink.user_id == user_id)).one()
        assert link.relation_type == "contradicts"
    _cleanup_emails([email])


@pytest.mark.asyncio
async def test_supersede_is_scoped_and_cross_tenant_isolation(monkeypatch):
    async def fake_embedding(_text: str) -> list[float]:
        return [1.0] + [0.0] * 1535

    monkeypatch.setattr(
        "app.api.routes.memories.embed_text",
        fake_embedding,
    )
    transport = httpx.ASGITransport(app=app)
    password = "MemoryPass1!"

    async def _register(client: httpx.AsyncClient, prefix: str) -> tuple[str, str]:
        email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
        response = await client.post(
            "/api/auth/register",
            json={"email": email, "password": password},
        )
        assert response.status_code == 201
        return response.json()["access_token"], email

    async def _create_memory(client: httpx.AsyncClient, token: str, content: str) -> str:
        response = await client.post(
            "/api/memories",
            json={"content": content},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 201
        return response.json()["id"]

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token1, email1 = await _register(client, "owner")
        token2, email2 = await _register(client, "other")
        source_id = await _create_memory(client, token1, "Old preference")
        replacement_id = await _create_memory(client, token1, "New preference")

        response = await client.post(
            f"/api/memories/{source_id}/supersede",
            json={"replacement_memory_id": replacement_id},
            headers={"Authorization": f"Bearer {token1}"},
        )
        assert response.status_code == 200
        assert response.json()["superseded_memory_id"] == source_id

        cross_tenant = await client.post(
            f"/api/memories/{source_id}/supersede",
            json={"replacement_memory_id": replacement_id},
            headers={"Authorization": f"Bearer {token2}"},
        )
        assert cross_tenant.status_code == 404

    _cleanup_emails([email1, email2])
