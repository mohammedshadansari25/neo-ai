import uuid

import httpx
import pytest
from sqlalchemy import delete, func, select

from app.config import get_settings
from app.db.models import (
    AgentTrace,
    CapturedItem,
    Memory,
    MemoryLink,
    MemorySource,
    User,
)
from app.db.session import SyncSessionLocal
from app.main import app
from app.worker.extraction import (
    ExtractedMemory,
    _consolidate_extracted_memories,
    extract_item_task,
)


def _create_capture_fixture() -> tuple[uuid.UUID, uuid.UUID]:
    user_id = uuid.uuid4()
    item_id = uuid.uuid4()
    email = f"worker-{uuid.uuid4().hex}@example.com"
    embedding = [1.0] + [0.0] * (get_settings().EMBEDDING_DIM - 1)

    with SyncSessionLocal.begin() as session:
        session.add(
            User(
                id=user_id,
                email=email,
                hashed_password="unused",
            )
        )
        session.flush()
        session.add(
            CapturedItem(
                id=item_id,
                user_id=user_id,
                source_type="text",
                raw_text="A captured reliability note.",
                content_hash=uuid.uuid4().hex * 2,
                extraction_status="queued",
            )
        )
        session.add(
            Memory(
                user_id=user_id,
                memory_type="semantic",
                content="Existing memory for conflict detection.",
                embedding=embedding,
                confidence=0.8,
                metadata_json={},
            )
        )

    return user_id, item_id


def _cleanup_users(user_ids: list[uuid.UUID]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.id.in_(user_ids)))


def _capture_counts(user_id: uuid.UUID, item_id: uuid.UUID) -> tuple[int, int, int]:
    with SyncSessionLocal() as session:
        memory_count = session.scalar(
            select(func.count(Memory.id)).where(Memory.user_id == user_id)
        )
        source_count = session.scalar(
            select(func.count(MemorySource.id)).where(
                MemorySource.user_id == user_id,
                MemorySource.item_id == item_id,
            )
        )
        link_count = session.scalar(
            select(func.count(MemoryLink.id)).where(
                MemoryLink.user_id == user_id,
            )
        )
    return memory_count or 0, source_count or 0, link_count or 0


def test_extraction_retries_and_duplicate_runs_are_idempotent(monkeypatch):
    user_id, item_id = _create_capture_fixture()
    attempts = 0

    def extract_text(raw_text: str | None) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary extraction failure")
        return (raw_text or "").strip()

    monkeypatch.setattr("app.worker.extraction._extract_text_content", extract_text)
    monkeypatch.setattr(
        "app.worker.extraction._extract_structured_memories",
        lambda text: [ExtractedMemory(content=text)],
    )
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda _text: [0.8, 0.6]
        + [0.0] * (get_settings().EMBEDDING_DIM - 2),
    )
    monkeypatch.setattr(
        "app.worker.extraction._publish_sse_event",
        lambda _url, _user_id, _event: None,
    )

    try:
        result = extract_item_task.apply(
            args=(str(item_id), str(user_id)),
            throw=False,
        )
        duplicate = extract_item_task.apply(
            args=(str(item_id), str(user_id)),
            throw=False,
        )

        assert result.successful()
        assert duplicate.successful()
        assert attempts == 2
        assert duplicate.result["status"] == "completed"
        assert _capture_counts(user_id, item_id) == (2, 1, 1)

    finally:
        _cleanup_users([user_id])


def test_exhausted_retries_record_failed_capture_state(monkeypatch):
    user_id, item_id = _create_capture_fixture()
    attempts = 0

    def fail_extraction(_raw_text: str | None) -> str:
        nonlocal attempts
        attempts += 1
        raise RuntimeError("source is temporarily unavailable")

    monkeypatch.setattr(
        "app.worker.extraction._extract_text_content",
        fail_extraction,
    )
    monkeypatch.setattr(
        "app.worker.extraction._publish_sse_event",
        lambda _url, _user_id, _event: None,
    )

    try:
        result = extract_item_task.apply(
            args=(str(item_id), str(user_id)),
            throw=False,
        )
        assert result.failed()
        assert attempts == extract_item_task.max_retries + 1

        with SyncSessionLocal() as session:
            item = session.scalar(
                select(CapturedItem).where(
                    CapturedItem.id == item_id,
                    CapturedItem.user_id == user_id,
                )
            )
            assert item is not None
            assert item.extraction_status == "failed"
            assert item.error_message == (
                "RuntimeError: source is temporarily unavailable"
            )
        assert _capture_counts(user_id, item_id) == (1, 0, 0)
    finally:
        _cleanup_users([user_id])


def test_worker_and_consolidation_cannot_cross_capture_tenants(monkeypatch):
    owner_id, item_id = _create_capture_fixture()
    foreign_id = uuid.uuid4()
    foreign_email = f"foreign-worker-{uuid.uuid4().hex}@example.com"
    with SyncSessionLocal.begin() as session:
        session.add(
            User(
                id=foreign_id,
                email=foreign_email,
                hashed_password="unused",
            )
        )

    monkeypatch.setattr(
        "app.worker.extraction._publish_sse_event",
        lambda _url, _user_id, _event: None,
    )

    try:
        result = extract_item_task.apply(
            args=(str(item_id), str(foreign_id)),
            throw=False,
        )
        assert result.result == {"status": "not_found", "item_id": str(item_id)}

        with SyncSessionLocal() as session:
            item = session.scalar(
                select(CapturedItem).where(
                    CapturedItem.id == item_id,
                    CapturedItem.user_id == owner_id,
                )
            )
            assert item is not None
            assert item.extraction_status == "queued"
            assert session.scalar(
                select(func.count(MemorySource.id)).where(
                    MemorySource.user_id == foreign_id,
                    MemorySource.item_id == item_id,
                )
            ) == 0

        with (
            SyncSessionLocal.begin() as session,
            pytest.raises(ValueError, match="Captured item not found for user"),
        ):
            _consolidate_extracted_memories(
                session,
                str(item_id),
                str(foreign_id),
                [ExtractedMemory(content="Foreign memory")],
                lambda *_args, **_kwargs: None,
            )
    finally:
        _cleanup_users([owner_id, foreign_id])


@pytest.mark.asyncio
async def test_capture_status_is_visible_only_to_owner(monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_ENABLED", False)
    emails: list[str] = []
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        owner_email = f"capture-owner-{uuid.uuid4().hex}@example.com"
        other_email = f"capture-other-{uuid.uuid4().hex}@example.com"
        owner = await client.post(
            "/api/auth/register",
            json={"email": owner_email, "password": "WorkerPass1!"},
        )
        other = await client.post(
            "/api/auth/register",
            json={"email": other_email, "password": "WorkerPass1!"},
        )
        assert owner.status_code == 201
        assert other.status_code == 201
        emails.extend([owner_email, other_email])
        owner_id = uuid.UUID(owner.json()["user"]["id"])

        item_id = uuid.uuid4()
        with SyncSessionLocal.begin() as session:
            session.add(
                CapturedItem(
                    id=item_id,
                    user_id=owner_id,
                    source_type="text",
                    raw_text="Private capture status",
                    content_hash=uuid.uuid4().hex * 2,
                    extraction_status="failed",
                    error_message="Temporary extraction failure",
                )
            )

        owner_status = await client.get(
            f"/api/capture/{item_id}",
            headers={
                "Authorization": f"Bearer {owner.json()['access_token']}"
            },
        )
        foreign_status = await client.get(
            f"/api/capture/{item_id}",
            headers={
                "Authorization": f"Bearer {other.json()['access_token']}"
            },
        )
        assert owner_status.status_code == 200
        assert owner_status.json()["extraction_status"] == "failed"
        assert owner_status.json()["error_message"] == "Temporary extraction failure"
        assert foreign_status.status_code == 404

    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


@pytest.mark.asyncio
async def test_agent_invocation_failure_is_recorded_for_run_owner(monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_ENABLED", False)
    email = f"agent-failure-{uuid.uuid4().hex}@example.com"
    thread_id = f"worker-failure-{uuid.uuid4()}"
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        registration = await client.post(
            "/api/auth/register",
            json={"email": email, "password": "WorkerPass1!"},
        )
        assert registration.status_code == 201
        token = registration.json()["access_token"]
        user_id = uuid.UUID(registration.json()["user"]["id"])

        async def fail_invocation(*_args, **_kwargs):
            raise RuntimeError("agent backend unavailable")

        monkeypatch.setattr("app.api.routes.agent._invoke_initial", fail_invocation)
        response = await client.post(
            "/api/agent/start",
            json={"prompt": "Create a weekly review plan", "thread_id": thread_id},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == 500

        run_status = await client.get(
            f"/api/agent/{thread_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert run_status.status_code == 200
        assert run_status.json()["status"] == "failed"
        assert run_status.json()["error_message"] == (
            "RuntimeError: agent backend unavailable"
        )

        with SyncSessionLocal() as session:
            failure_trace = session.scalar(
                select(AgentTrace).where(
                    AgentTrace.user_id == user_id,
                    AgentTrace.thread_id == thread_id,
                    AgentTrace.step_name == "run_failure",
                )
            )
            assert failure_trace is not None
            assert failure_trace.status == "failed"

    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email == email))
