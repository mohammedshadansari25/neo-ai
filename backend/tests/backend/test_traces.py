import uuid
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import delete, select

from app.config import get_settings
from app.db.models import (
    AgentRun,
    AgentTrace,
    Goal,
    Memory,
    OpenLoop,
    User,
)
from app.db.session import SyncSessionLocal
from app.main import app


async def _register(client: httpx.AsyncClient, prefix: str) -> tuple[str, str, uuid.UUID]:
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "TracePass1!"},
    )
    assert response.status_code == 201
    data = response.json()
    return data["access_token"], email, uuid.UUID(data["user"]["id"])


def _cleanup(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


@pytest.mark.asyncio
async def test_run_and_thread_trace_listing_is_ordered_and_user_scoped():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, email_a, user_a = await _register(client, "trace-owner")
        token_b, email_b, _ = await _register(client, "trace-other")
        emails.extend([email_a, email_b])
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}
        thread_id = f"trace-{uuid.uuid4().hex}"
        second_thread_id = f"trace-{uuid.uuid4().hex}"

        with SyncSessionLocal.begin() as session:
            session.add_all(
                [
                    AgentRun(
                        user_id=user_a,
                        thread_id=thread_id,
                        workflow_name="day5_agent",
                        status="completed",
                        state_version=4,
                    ),
                    AgentRun(
                        user_id=user_a,
                        thread_id=second_thread_id,
                        workflow_name="day5_agent",
                        status="interrupted",
                        state_version=3,
                    ),
                    AgentTrace(
                        user_id=user_a,
                        thread_id=thread_id,
                        workflow_name="day5_agent",
                        step_name="memory_retrieval",
                        status="success",
                    ),
                    AgentTrace(
                        user_id=user_a,
                        thread_id=thread_id,
                        workflow_name="day5_agent",
                        step_name="planning",
                        status="success",
                    ),
                    AgentTrace(
                        user_id=user_a,
                        thread_id=thread_id,
                        workflow_name="day5_agent",
                        step_name="execute",
                        status="success",
                    ),
                ]
            )
            session.flush()
            stored_steps = session.scalars(
                select(AgentTrace)
                .where(
                    AgentTrace.user_id == user_a,
                    AgentTrace.thread_id == thread_id,
                )
                .order_by(AgentTrace.event_seq.asc())
            ).all()
            expected_steps = [trace.step_name for trace in stored_steps]

        runs = await client.get("/api/traces/runs", headers=headers_a)
        assert runs.status_code == 200
        assert {run["thread_id"] for run in runs.json()} == {
            thread_id,
            second_thread_id,
        }

        traces = await client.get(
            f"/api/traces/threads/{thread_id}",
            headers=headers_a,
        )
        assert traces.status_code == 200
        trace_rows = traces.json()
        assert [trace["step_name"] for trace in trace_rows] == expected_steps
        assert [trace["event_seq"] for trace in trace_rows] == sorted(
            trace["event_seq"] for trace in trace_rows
        )

        foreign_runs = await client.get("/api/traces/runs", headers=headers_b)
        assert foreign_runs.status_code == 200
        assert foreign_runs.json() == []
        foreign_traces = await client.get(
            f"/api/traces/threads/{thread_id}",
            headers=headers_b,
        )
        assert foreign_traces.status_code == 404

    _cleanup(emails)


@pytest.mark.asyncio
async def test_summary_metrics_are_scoped_to_authenticated_user():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, email_a, user_a = await _register(client, "summary-owner")
        token_b, email_b, _ = await _register(client, "summary-other")
        emails.extend([email_a, email_b])

        with SyncSessionLocal.begin() as session:
            session.add_all(
                [
                    Memory(
                        user_id=user_a,
                        memory_type="semantic",
                        content="A visible memory",
                        embedding=[1.0] + [0.0] * (get_settings().EMBEDDING_DIM - 1),
                        metadata_json={},
                    ),
                    Memory(
                        user_id=user_a,
                        memory_type="episodic",
                        content="A deleted memory",
                        embedding=[1.0] + [0.0] * (get_settings().EMBEDDING_DIM - 1),
                        metadata_json={},
                        deleted_at=datetime.now(UTC),
                    ),
                    Goal(user_id=user_a, title="Active goal", status="active"),
                    Goal(user_id=user_a, title="Completed goal", status="completed"),
                    OpenLoop(
                        user_id=user_a,
                        title="Open loop",
                        loop_type="unfinished_task",
                        status="detected",
                    ),
                    OpenLoop(
                        user_id=user_a,
                        title="Completed loop",
                        loop_type="deadline",
                        status="completed",
                    ),
                    AgentRun(
                        user_id=user_a,
                        thread_id=f"summary-{uuid.uuid4().hex}",
                        workflow_name="day5_agent",
                        status="completed",
                        state_version=4,
                    ),
                    AgentRun(
                        user_id=user_a,
                        thread_id=f"summary-{uuid.uuid4().hex}",
                        workflow_name="day5_agent",
                        status="failed",
                        state_version=4,
                    ),
                ]
            )

        owner_summary = await client.get(
            "/api/traces/summary",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert owner_summary.status_code == 200
        assert owner_summary.json() == {
            "memories": 1,
            "active_goals": 1,
            "open_loops": 1,
            "agent_runs": 2,
        }

        other_summary = await client.get(
            "/api/traces/summary",
            headers={"Authorization": f"Bearer {token_b}"},
        )
        assert other_summary.status_code == 200
        assert other_summary.json() == {
            "memories": 0,
            "active_goals": 0,
            "open_loops": 0,
            "agent_runs": 0,
        }

    _cleanup(emails)
