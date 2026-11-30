import asyncio
import uuid
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import delete, select

from app.db.models import OpenLoop, User
from app.db.session import SyncSessionLocal
from app.main import app
from app.services.agent_graph import _postgres_connection_string


async def _embedding(_text: str) -> list[float]:
    return [1.0] + [0.0] * 1535


async def _register(client: httpx.AsyncClient, prefix: str) -> tuple[str, str]:
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "AgentPass1!"},
    )
    assert response.status_code == 201
    return response.json()["access_token"], email


def _cleanup(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


@pytest.mark.parametrize(
    "driver",
    ["postgresql+asyncpg", "postgresql+psycopg"],
)
def test_agent_checkpointer_dsn_normalizes_driver_and_preserves_credentials(
    monkeypatch, driver: str
):
    monkeypatch.setattr(
        "app.services.agent_graph.get_settings",
        lambda: SimpleNamespace(
            DATABASE_SYNC_URL=f"{driver}://neo:p%40ss@db.example:5432/neodb_test"
        ),
    )

    assert _postgres_connection_string() == (
        "postgresql://neo:p%40ss@db.example:5432/neodb_test"
    )


def test_agent_checkpointer_dsn_rejects_implicit_os_user(monkeypatch):
    monkeypatch.setattr(
        "app.services.agent_graph.get_settings",
        lambda: SimpleNamespace(DATABASE_SYNC_URL="postgresql:///neodb_test"),
    )

    with pytest.raises(ValueError, match="username, host, and database"):
        _postgres_connection_string()


@pytest.fixture(autouse=True)
def _mock_agent_memory(monkeypatch):
    monkeypatch.setattr("app.services.agent_graph.embed_text", _embedding)

    async def _hybrid_search(**_kwargs):
        return []

    monkeypatch.setattr("app.services.agent_graph.hybrid_search", _hybrid_search)


@pytest.mark.asyncio
async def test_interrupt_approval_postcondition_and_rejection():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email = await _register(client, "agent")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}

        paused = await client.post(
            "/api/agent/start",
            headers=headers,
            json={
                "prompt": "Create an open loop",
                "idempotency_key": "a" * 64,
                "action": {
                    "action": "create_open_loop",
                    "title": "Review proposal",
                    "description": "Review the proposal",
                    "loop_type": "unfinished_task",
                },
            },
        )
        assert paused.status_code == 201
        paused_json = paused.json()
        assert paused_json["interrupted"] is True
        thread_id = paused_json["run"]["thread_id"]

        approved = await client.post(
            f"/api/agent/threads/{thread_id}/resume",
            headers=headers,
            json={"approved": True},
        )
        assert approved.status_code == 200
        approved_json = approved.json()
        assert approved_json["run"]["status"] == "completed"
        assert approved_json["state"]["db_written"] is True
        written_id = approved_json["state"]["written_id"]
        assert written_id is not None

        with SyncSessionLocal() as session:
            loop = session.scalars(
                select(OpenLoop).where(
                    OpenLoop.id == uuid.UUID(written_id),
                )
            ).one()
            assert loop.title == "Review proposal"

        rejected_token, rejected_email = await _register(client, "agent-reject")
        emails.append(rejected_email)
        rejected_headers = {"Authorization": f"Bearer {rejected_token}"}
        rejected_pause = await client.post(
            "/api/agent/run",
            headers=rejected_headers,
            json={
                "prompt": "Create a goal",
                "action": {
                    "action": "create_goal",
                    "title": "Learn Rust",
                },
            },
        )
        assert rejected_pause.status_code == 201
        rejected_thread = rejected_pause.json()["run"]["thread_id"]
        rejected = await client.post(
            f"/api/agent/{rejected_thread}/resume",
            headers=rejected_headers,
            json={"approved": False, "reason": "not now"},
        )
        assert rejected.status_code == 200
        assert rejected.json()["run"]["status"] == "rejected"

    _cleanup(emails)


@pytest.mark.asyncio
async def test_concurrent_double_resume_returns_409():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email = await _register(client, "agent-conflict")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}
        paused = await client.post(
            "/api/agent",
            headers=headers,
            json={
                "prompt": "Create open loop",
                "action": {
                    "action": "create_open_loop",
                    "title": "Concurrent task",
                    "loop_type": "deadline",
                },
            },
        )
        thread_id = paused.json()["run"]["thread_id"]

        first, second = await asyncio.gather(
            client.post(
                f"/api/agent/threads/{thread_id}/resume",
                headers=headers,
                json={"approved": True},
            ),
            client.post(
                f"/api/agent/threads/{thread_id}/resume",
                headers=headers,
                json={"approved": True},
            ),
        )
        statuses = sorted([first.status_code, second.status_code])
        assert statuses == [200, 409]

    _cleanup(emails)


@pytest.mark.asyncio
async def test_tenant_isolation_and_invalid_resume():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, email_a = await _register(client, "agent-a")
        token_b, email_b = await _register(client, "agent-b")
        emails.extend([email_a, email_b])
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        paused = await client.post(
            "/api/agent/start",
            headers=headers_a,
            json={
                "prompt": "Create open loop",
                "action": {
                    "action": "create_open_loop",
                    "title": "Private loop",
                    "loop_type": "knowledge_gap",
                },
            },
        )
        thread_id = paused.json()["run"]["thread_id"]

        foreign = await client.get(
            f"/api/agent/threads/{thread_id}",
            headers=headers_b,
        )
        assert foreign.status_code == 404

        foreign_resume = await client.post(
            f"/api/agent/threads/{thread_id}/resume",
            headers=headers_b,
            json={"approved": True},
        )
        assert foreign_resume.status_code == 404

        inspect = await client.get(
            f"/api/agent/threads/{thread_id}",
            headers=headers_a,
        )
        assert inspect.status_code == 200

    _cleanup(emails)
