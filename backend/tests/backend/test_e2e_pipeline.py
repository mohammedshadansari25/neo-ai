import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import jwt
import pytest
from sqlalchemy import delete, select

from app.config import get_settings
from app.db.models import (
    AgentRun,
    AgentTrace,
    CapturedItem,
    Goal,
    Memory,
    MemorySource,
    OpenLoop,
    User,
)
from app.db.session import SyncSessionLocal
from app.main import app
from app.worker.extraction import (
    ExtractedMemory,
    extract_item_task,
)


async def _register(
    client: httpx.AsyncClient,
    prefix: str,
) -> tuple[str, str, uuid.UUID]:
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "PipelinePass1!"},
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
async def test_capture_to_agent_approval_full_lifecycle(monkeypatch):
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    user_id: uuid.UUID | None = None

    def run_extraction_inline(item_id: str, captured_user_id: str):
        extract_item_task.run(item_id, captured_user_id)
        return SimpleNamespace(id="inline-extraction")

    async def embed_text(text: str) -> list[float]:
        return _embedding(0 if text.strip() else 1)

    def extract_memories(text: str) -> list[ExtractedMemory]:
        return [ExtractedMemory(content=text, confidence=0.95)]

    emitted_events: list[tuple[str, str, dict[str, Any]]] = []

    def record_event(redis_url: str, captured_user_id: str, event: dict[str, Any]) -> None:
        emitted_events.append((redis_url, captured_user_id, event))

    monkeypatch.setattr(
        "app.api.routes.capture.extract_item_task",
        SimpleNamespace(delay=run_extraction_inline),
    )
    monkeypatch.setattr("app.worker.extraction._extract_structured_memories", extract_memories)
    monkeypatch.setattr(
        "app.worker.extraction._embed_sync",
        lambda text: _embedding(0 if text.strip() else 1),
    )
    monkeypatch.setattr("app.worker.extraction._publish_sse_event", record_event)
    monkeypatch.setattr("app.api.routes.memories.embed_text", embed_text)
    monkeypatch.setattr("app.services.agent_graph.embed_text", embed_text)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email, user_id = await _register(client, "pipeline")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}

        capture = await client.post(
            "/api/capture/text",
            headers=headers,
            json={
                "title": "Tea preference",
                "text": "My morning routine: I prefer green tea every morning.",
            },
        )
        assert capture.status_code == 202
        item_id = uuid.UUID(capture.json()["id"])
        assert any(event["event"] == "capture.done" for _, _, event in emitted_events)

        with SyncSessionLocal() as session:
            captured_item = session.scalar(
                select(CapturedItem).where(
                    CapturedItem.id == item_id,
                    CapturedItem.user_id == user_id,
                )
            )
            assert captured_item is not None
            assert captured_item.extraction_status == "completed"
            memory_source = session.scalar(
                select(MemorySource).where(
                    MemorySource.user_id == user_id,
                    MemorySource.item_id == item_id,
                )
            )
            assert memory_source is not None
            memory_id = memory_source.memory_id

        search = await client.post(
            "/api/memories/search",
            headers=headers,
            json={"query": "green tea morning", "limit": 10},
        )
        assert search.status_code == 200
        assert any(memory["id"] == str(memory_id) for memory in search.json()["results"])

        start = await client.post(
            "/api/agent/start",
            headers=headers,
            json={
                "thread_id": f"pipeline-{uuid.uuid4().hex}",
                "prompt": "Create a goal informed by my morning preference",
                "action": {
                    "action": "create_goal",
                    "title": "Plan a green tea routine",
                    "description": "Use the captured morning preference.",
                },
            },
        )
        assert start.status_code == 201
        paused = start.json()
        assert paused["interrupted"] is True
        thread_id = paused["run"]["thread_id"]
        assert any(
            memory["id"] == str(memory_id)
            for memory in paused["state"]["retrieved_memories"]
        )

        resumed = await client.post(
            f"/api/agent/threads/{thread_id}/resume",
            headers=headers,
            json={"approved": True},
        )
        assert resumed.status_code == 200
        result = resumed.json()
        assert result["run"]["status"] == "completed"
        assert result["state"]["db_written"] is True
        goal_id = uuid.UUID(result["state"]["written_id"])

        with SyncSessionLocal() as session:
            goal = session.scalar(
                select(Goal).where(
                    Goal.id == goal_id,
                    Goal.user_id == user_id,
                )
            )
            assert goal is not None
            assert goal.title == "Plan a green tea routine"

        loop_start = await client.post(
            "/api/agent/start",
            headers=headers,
            json={
                "thread_id": f"pipeline-loop-{uuid.uuid4().hex}",
                "goal_id": str(goal_id),
                "prompt": "Track my morning green tea routine as an open loop",
                "action": {
                    "action": "create_open_loop",
                    "title": "Prepare green tea supplies",
                    "loop_type": "unfinished_task",
                },
            },
        )
        assert loop_start.status_code == 201
        loop_paused = loop_start.json()
        assert loop_paused["interrupted"] is True
        loop_thread_id = loop_paused["run"]["thread_id"]
        loop_resumed = await client.post(
            f"/api/agent/threads/{loop_thread_id}/resume",
            headers=headers,
            json={"approved": True},
        )
        assert loop_resumed.status_code == 200
        assert loop_resumed.json()["state"]["db_written"] is True
        loop_id = uuid.UUID(loop_resumed.json()["state"]["written_id"])

        with SyncSessionLocal() as session:
            open_loop = session.scalar(
                select(OpenLoop).where(
                    OpenLoop.id == loop_id,
                    OpenLoop.user_id == user_id,
                )
            )
            assert open_loop is not None
            assert open_loop.goal_id == goal_id
            assert open_loop.title == "Prepare green tea supplies"

        trace_response = await client.get(
            f"/api/traces/threads/{thread_id}",
            headers=headers,
        )
        assert trace_response.status_code == 200
        traces = trace_response.json()
        assert [trace["event_seq"] for trace in traces] == sorted(
            trace["event_seq"] for trace in traces
        )
        execute_trace = next(
            trace
            for trace in traces
            if trace["step_name"] == "execute" and trace["status"] == "success"
        )
        assert execute_trace["output_summary"]["postcondition"] is True
        assert execute_trace["output_summary"]["written_id"] == str(goal_id)

        loop_trace_response = await client.get(
            f"/api/traces/threads/{loop_thread_id}",
            headers=headers,
        )
        assert loop_trace_response.status_code == 200
        loop_execute_trace = next(
            trace
            for trace in loop_trace_response.json()
            if trace["step_name"] == "execute" and trace["status"] == "success"
        )
        assert loop_execute_trace["output_summary"]["written_id"] == str(loop_id)

        summary = await client.get("/api/traces/summary", headers=headers)
        assert summary.status_code == 200
        assert summary.json() == {
            "memories": 1,
            "active_goals": 1,
            "open_loops": 1,
            "agent_runs": 2,
        }

    _cleanup(emails)


@pytest.mark.asyncio
async def test_unauthenticated_and_invalid_tokens_are_rejected():
    transport = httpx.ASGITransport(app=app)
    memory_id = str(uuid.uuid4())
    goal_id = str(uuid.uuid4())
    loop_id = str(uuid.uuid4())
    thread_id = f"auth-check-{uuid.uuid4().hex}"

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        protected_requests: list[tuple[str, str, dict[str, Any]]] = [
            ("GET", "/api/me", {}),
            ("POST", "/api/capture/text", {"json": {"text": "valid capture text"}}),
            ("POST", "/api/capture/url", {"json": {"url": "https://example.com/article"}}),
            (
                "POST",
                "/api/capture/file",
                {"files": {"file": ("sample.png", b"not-a-real-image", "image/png")}},
            ),
            ("GET", "/api/events/stream", {}),
            ("GET", "/api/memories", {}),
            ("POST", "/api/memories", {"json": {"content": "valid memory"}}),
            (
                "POST",
                "/api/memories/search",
                {"json": {"query": "valid query", "limit": 10}},
            ),
            ("GET", f"/api/memories/{memory_id}", {}),
            ("DELETE", f"/api/memories/{memory_id}", {}),
            (
                "POST",
                f"/api/memories/{memory_id}/supersede",
                {"json": {"replacement_memory_id": str(uuid.uuid4())}},
            ),
            ("POST", "/api/agent", {"json": {"prompt": "Start a workflow"}}),
            ("POST", "/api/agent/start", {"json": {"prompt": "Start a workflow"}}),
            ("POST", "/api/agent/run", {"json": {"prompt": "Start a workflow"}}),
            ("GET", f"/api/agent/{thread_id}", {}),
            ("GET", f"/api/agent/threads/{thread_id}", {}),
            (
                "POST",
                f"/api/agent/{thread_id}/resume",
                {"json": {"approved": True}},
            ),
            (
                "POST",
                f"/api/agent/threads/{thread_id}/resume",
                {"json": {"approved": True}},
            ),
            ("POST", "/api/goals", {"json": {"title": "Valid goal"}}),
            ("GET", "/api/goals", {}),
            ("GET", f"/api/goals/{goal_id}", {}),
            ("PATCH", f"/api/goals/{goal_id}", {"json": {"progress_pct": 10}}),
            ("DELETE", f"/api/goals/{goal_id}", {}),
            (
                "POST",
                "/api/open-loops",
                {"json": {"title": "Valid loop", "loop_type": "deadline"}},
            ),
            ("GET", "/api/open-loops", {}),
            ("GET", f"/api/open-loops/{loop_id}", {}),
            (
                "PATCH",
                f"/api/open-loops/{loop_id}",
                {"json": {"status": "completed"}},
            ),
            ("DELETE", f"/api/open-loops/{loop_id}", {}),
            ("GET", "/api/traces/runs", {}),
            ("GET", f"/api/traces/threads/{thread_id}", {}),
            ("GET", "/api/traces/summary", {}),
        ]
        for method, path, kwargs in protected_requests:
            response = await client.request(method, path, **kwargs)
            assert response.status_code == 401, f"{method} {path}: {response.status_code}"

        settings = get_settings()
        invalid_headers = {"Authorization": "Bearer not-a-valid-jwt"}
        invalid = await client.get("/api/traces/summary", headers=invalid_headers)
        assert invalid.status_code == 401

        expired_token = jwt.encode(
            {
                "sub": str(uuid.uuid4()),
                "type": "access",
                "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
                "exp": int((datetime.now(UTC) - timedelta(hours=1)).timestamp()),
            },
            settings.JWT_SECRET_KEY,
            algorithm=settings.JWT_ALGORITHM,
        )
        expired = await client.get(
            "/api/traces/summary",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert expired.status_code == 401


@pytest.mark.asyncio
async def test_cross_user_resources_and_supersede_edge_cases_are_isolated(monkeypatch):
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []

    async def embed_query(text: str) -> list[float]:
        return _embedding(0 if text.strip() else 1)

    monkeypatch.setattr("app.api.routes.memories.embed_text", embed_query)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, email_a, user_a = await _register(client, "isolation-owner")
        token_b, email_b, user_b = await _register(client, "isolation-other")
        emails.extend([email_a, email_b])
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        superseded_id = uuid.uuid4()
        replacement_id = uuid.uuid4()
        active_memory_id = uuid.uuid4()
        private_memory_content = "ultraviolet platypus secret handbook"
        private_goal_id = uuid.uuid4()
        private_loop_id = uuid.uuid4()
        private_thread_id = f"private-{uuid.uuid4().hex}"
        private_trace_id = uuid.uuid4()
        own_memory_id = uuid.uuid4()

        with SyncSessionLocal.begin() as session:
            replacement = Memory(
                id=replacement_id,
                user_id=user_a,
                memory_type="semantic",
                content="Current private memory",
                embedding=_embedding(),
                metadata_json={},
            )
            session.add(replacement)
            session.flush()
            session.add_all(
                [
                    Memory(
                        id=superseded_id,
                        user_id=user_a,
                        memory_type="semantic",
                        content="Old private memory",
                        embedding=_embedding(),
                        metadata_json={},
                        superseded_by=replacement_id,
                    ),
                    Memory(
                        id=active_memory_id,
                        user_id=user_a,
                        memory_type="semantic",
                        content=private_memory_content,
                        embedding=_embedding(),
                        metadata_json={},
                    ),
                    Memory(
                        id=own_memory_id,
                        user_id=user_b,
                        memory_type="semantic",
                        content="A separate personal note",
                        embedding=_embedding(1),
                        metadata_json={},
                    ),
                    Goal(
                        id=private_goal_id,
                        user_id=user_a,
                        title="Private goal",
                        status="active",
                    ),
                    OpenLoop(
                        id=private_loop_id,
                        user_id=user_a,
                        title="Private loop",
                        loop_type="deadline",
                        status="detected",
                    ),
                    AgentRun(
                        user_id=user_a,
                        thread_id=private_thread_id,
                        workflow_name="day5_agent",
                        status="interrupted",
                        state_version=3,
                    ),
                    AgentTrace(
                        id=private_trace_id,
                        user_id=user_a,
                        thread_id=private_thread_id,
                        workflow_name="day5_agent",
                        step_name="private_step",
                        status="success",
                    ),
                ]
            )

        replacement_attempt = await client.post(
            f"/api/memories/{superseded_id}/supersede",
            headers=headers_a,
            json={"replacement_memory_id": str(active_memory_id)},
        )
        assert replacement_attempt.status_code == 409
        foreign_source_attempt = await client.post(
            f"/api/memories/{active_memory_id}/supersede",
            headers=headers_b,
            json={"replacement_memory_id": str(own_memory_id)},
        )
        assert foreign_source_attempt.status_code == 404
        foreign_replacement_attempt = await client.post(
            f"/api/memories/{own_memory_id}/supersede",
            headers=headers_b,
            json={"replacement_memory_id": str(active_memory_id)},
        )
        assert foreign_replacement_attempt.status_code == 404

        assert (
            await client.get(f"/api/memories/{active_memory_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.delete(f"/api/memories/{active_memory_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.get(f"/api/goals/{private_goal_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.patch(
                f"/api/goals/{private_goal_id}",
                headers=headers_b,
                json={"progress_pct": 90},
            )
        ).status_code == 404
        assert (
            await client.delete(f"/api/goals/{private_goal_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.get(f"/api/open-loops/{private_loop_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.patch(
                f"/api/open-loops/{private_loop_id}",
                headers=headers_b,
                json={"status": "completed"},
            )
        ).status_code == 404
        assert (
            await client.delete(f"/api/open-loops/{private_loop_id}", headers=headers_b)
        ).status_code == 404
        assert (
            await client.get(
                f"/api/agent/threads/{private_thread_id}",
                headers=headers_b,
            )
        ).status_code == 404
        assert (
            await client.get(
                f"/api/traces/threads/{private_thread_id}",
                headers=headers_b,
            )
        ).status_code == 404

        own_memories = await client.get("/api/memories", headers=headers_b)
        assert own_memories.status_code == 200
        assert {memory["id"] for memory in own_memories.json()} == {str(own_memory_id)}
        search = await client.post(
            "/api/memories/search",
            headers=headers_b,
            json={"query": private_memory_content, "limit": 10},
        )
        assert search.status_code == 200
        assert all(memory["user_id"] == str(user_b) for memory in search.json()["results"])
        assert all(memory["id"] != str(active_memory_id) for memory in search.json()["results"])

        assert (await client.get("/api/goals", headers=headers_b)).json() == []
        assert (await client.get("/api/open-loops", headers=headers_b)).json() == []
        assert (await client.get("/api/traces/runs", headers=headers_b)).json() == []
        summary = await client.get("/api/traces/summary", headers=headers_b)
        assert summary.status_code == 200
        assert summary.json() == {
            "memories": 1,
            "active_goals": 0,
            "open_loops": 0,
            "agent_runs": 0,
        }

        with SyncSessionLocal() as session:
            superseded = session.scalar(
                select(Memory).where(
                    Memory.id == superseded_id,
                    Memory.user_id == user_a,
                )
            )
            assert superseded is not None
            assert superseded.superseded_by == replacement_id

    _cleanup(emails)
