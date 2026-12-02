import uuid
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from sqlalchemy import delete

from app.config import get_settings
from app.db.models import User
from app.db.session import SyncSessionLocal
from app.main import app
from app.worker.extraction import ExtractedMemory, extract_item_task


async def _register(
    client: httpx.AsyncClient,
    prefix: str,
) -> tuple[str, str, uuid.UUID]:
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "ReleasePass1!"},
    )
    assert response.status_code == 201
    data = response.json()
    return data["access_token"], email, uuid.UUID(data["user"]["id"])


def _cleanup(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


def _embedding(index: int = 0) -> list[float]:
    values = [0.0] * get_settings().EMBEDDING_DIM
    values[index] = 1.0
    return values


@pytest.mark.asyncio
async def test_release_health_endpoints_propagate_request_id():
    transport = httpx.ASGITransport(app=app)
    request_id = "release-smoke-health"
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        live = await client.get(
            "/health/live",
            headers={"X-Request-ID": request_id},
        )
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}
        assert live.headers["X-Request-ID"] == request_id

        ready = await client.get(
            "/health/ready",
            headers={"X-Request-ID": request_id},
        )
        assert ready.status_code == 200
        assert ready.json() == {"postgres": "ok", "redis": "ok"}
        assert ready.headers["X-Request-ID"] == request_id


@pytest.mark.asyncio
async def test_release_user_lifecycle_summary_export_and_trace_consistency(monkeypatch):
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    emitted_events: list[dict[str, Any]] = []

    def run_extraction_inline(item_id: str, user_id: str):
        extract_item_task.run(item_id, user_id)
        return SimpleNamespace(id="inline-extraction")

    def record_event(
        redis_url: str,
        user_id: str,
        event: dict[str, Any],
    ) -> None:
        emitted_events.append(event)

    async def embed_text(text: str) -> list[float]:
        return _embedding(0 if text.strip() else 1)

    monkeypatch.setattr(
        "app.api.routes.capture.extract_item_task",
        SimpleNamespace(delay=run_extraction_inline),
    )
    monkeypatch.setattr(
        "app.worker.extraction._extract_structured_memories",
        lambda text: [ExtractedMemory(content=text, confidence=0.95)],
    )
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda text: _embedding(0 if text.strip() else 1),
    )
    monkeypatch.setattr("app.worker.extraction._publish_sse_event", record_event)
    monkeypatch.setattr(
        "app.api.routes.memories.embed_text",
        embed_text,
    )
    monkeypatch.setattr("app.services.agent_graph.embed_text", embed_text)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email, user_id = await _register(client, "release-owner")
        other_token, other_email, _ = await _register(client, "release-other")
        emails.extend([email, other_email])
        headers = {"Authorization": f"Bearer {token}"}
        other_headers = {"Authorization": f"Bearer {other_token}"}

        foreign_goal = await client.post(
            "/api/goals",
            headers=other_headers,
            json={"title": "Foreign release goal"},
        )
        assert foreign_goal.status_code == 201

        capture = await client.post(
            "/api/capture/text",
            headers=headers,
            json={
                "title": "Release smoke capture",
                "text": "Release verification memory for green tea routines.",
            },
        )
        assert capture.status_code == 202
        capture_id = capture.json()["id"]
        assert any(event.get("event") == "capture.done" for event in emitted_events)
        capture_status = await client.get(
            f"/api/capture/{capture_id}",
            headers=headers,
        )
        assert capture_status.status_code == 200

        search = await client.post(
            "/api/memories/search",
            headers=headers,
            json={"query": "green tea routines", "limit": 10},
        )
        assert search.status_code == 200
        assert search.json()["results"]

        goal = await client.post(
            "/api/goals",
            headers=headers,
            json={"title": "Release smoke goal", "status": "active"},
        )
        assert goal.status_code == 201
        goal_id = goal.json()["id"]
        loop = await client.post(
            "/api/open-loops",
            headers=headers,
            json={
                "goal_id": goal_id,
                "title": "Release smoke loop",
                "loop_type": "unfinished_task",
            },
        )
        assert loop.status_code == 201

        thread_id = f"release-smoke-{uuid.uuid4().hex}"
        started = await client.post(
            "/api/agent/start",
            headers=headers,
            json={
                "thread_id": thread_id,
                "goal_id": goal_id,
                "prompt": "Track the release smoke goal",
                "action": {
                    "action": "create_open_loop",
                    "title": "Agent-created release loop",
                    "loop_type": "unfinished_task",
                },
            },
        )
        assert started.status_code == 201
        assert started.json()["interrupted"] is True
        resumed = await client.post(
            f"/api/agent/threads/{thread_id}/resume",
            headers=headers,
            json={"approved": True},
        )
        assert resumed.status_code == 200
        assert resumed.json()["run"]["status"] == "completed"

        summary = await client.get("/api/auth/me/summary", headers=headers)
        exported = await client.get("/api/auth/me/export", headers=headers)
        trace_summary = await client.get("/api/traces/summary", headers=headers)
        assert summary.status_code == exported.status_code == trace_summary.status_code == 200
        summary_data = summary.json()
        export_data = exported.json()
        trace_data = trace_summary.json()

        assert summary_data["id"] == str(user_id)
        assert summary_data["active_memories"] == trace_data["memories"] == 1
        assert summary_data["active_goals"] == trace_data["active_goals"] == 1
        assert summary_data["open_loops"] == trace_data["open_loops"] == 2
        assert summary_data["agent_runs"] == trace_data["agent_runs"] == 1
        assert summary_data["captured_items"] == 1
        assert export_data["profile"]["id"] == str(user_id)
        assert len(export_data["memories"]) == 1
        assert {item["id"] for item in export_data["goals"]} == {goal_id}
        assert len(export_data["open_loops"]) == 2
        assert all(
            "Foreign release goal" not in item["title"]
            for item in export_data["goals"]
        )
    _cleanup(emails)


@pytest.mark.asyncio
async def test_release_protected_route_groups_reject_unauthenticated_requests():
    transport = httpx.ASGITransport(app=app)
    requests = [
        ("GET", "/api/memories", {}),
        (
            "POST",
            "/api/capture/text",
            {"json": {"title": "Unauthorized", "text": "Valid capture content"}},
        ),
        ("GET", "/api/goals", {}),
        ("GET", "/api/open-loops", {}),
        (
            "POST",
            "/api/agent/start",
            {"json": {"prompt": "Unauthorized agent request"}},
        ),
        ("GET", "/api/traces/runs", {}),
        ("GET", "/api/auth/me/summary", {}),
        ("GET", "/api/auth/me/export", {}),
    ]

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for method, path, kwargs in requests:
            response = await client.request(method, path, **kwargs)
            assert response.status_code == 401, (
                f"Expected 401 for {method} {path}, got {response.status_code}"
            )
