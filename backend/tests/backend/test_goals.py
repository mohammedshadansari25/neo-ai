import uuid

import httpx
import pytest
from sqlalchemy import delete

from app.db.models import User
from app.db.session import SyncSessionLocal
from app.main import app


async def _register(client: httpx.AsyncClient, prefix: str) -> tuple[str, str]:
    email = f"{prefix}-{uuid.uuid4().hex[:8]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "GoalPass1!"},
    )
    assert response.status_code == 201
    return response.json()["access_token"], email


def _cleanup(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


@pytest.mark.asyncio
async def test_goal_crud_status_filter_and_progress_update():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email = await _register(client, "goals")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}

        created = await client.post(
            "/api/goals",
            headers=headers,
            json={
                "title": "Ship Neo AI",
                "description": "Complete the implementation",
                "status": "active",
                "progress_pct": 10,
            },
        )
        assert created.status_code == 201
        goal = created.json()
        goal_id = goal["id"]
        assert goal["title"] == "Ship Neo AI"
        assert goal["progress_pct"] == 10

        updated = await client.patch(
            f"/api/goals/{goal_id}",
            headers=headers,
            json={
                "status": "stalled",
                "progress_pct": 35,
                "description": "Waiting on a dependency",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["status"] == "stalled"
        assert updated.json()["progress_pct"] == 35
        assert updated.json()["description"] == "Waiting on a dependency"

        stalled = await client.get(
            "/api/goals",
            headers=headers,
            params={"status": "stalled"},
        )
        assert stalled.status_code == 200
        assert [item["id"] for item in stalled.json()] == [goal_id]

        fetched = await client.get(f"/api/goals/{goal_id}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["id"] == goal_id

        deleted = await client.delete(f"/api/goals/{goal_id}", headers=headers)
        assert deleted.status_code == 204
        missing = await client.get(f"/api/goals/{goal_id}", headers=headers)
        assert missing.status_code == 404

    _cleanup(emails)


@pytest.mark.asyncio
async def test_open_loop_crud_status_filter_and_goal_relation():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token, email = await _register(client, "loops")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}

        goal = (
            await client.post(
                "/api/goals",
                headers=headers,
                json={"title": "Prepare release"},
            )
        ).json()

        created = await client.post(
            "/api/open-loops",
            headers=headers,
            json={
                "goal_id": goal["id"],
                "title": "Run release checklist",
                "description": "Verify the deployment",
                "loop_type": "unfinished_task",
                "status": "detected",
                "priority_score": 0.75,
                "proposed_tool_payload": {"workflow": "release"},
            },
        )
        assert created.status_code == 201
        loop = created.json()
        loop_id = loop["id"]
        assert loop["goal_id"] == goal["id"]
        assert loop["priority_score"] == 0.75

        updated = await client.patch(
            f"/api/open-loops/{loop_id}",
            headers=headers,
            json={
                "status": "completed",
                "priority_score": 1.0,
                "description": "Checklist complete",
            },
        )
        assert updated.status_code == 200
        assert updated.json()["status"] == "completed"
        assert updated.json()["priority_score"] == 1.0

        filtered = await client.get(
            "/api/open-loops",
            headers=headers,
            params={"status": "completed"},
        )
        assert filtered.status_code == 200
        assert [item["id"] for item in filtered.json()] == [loop_id]

        fetched = await client.get(f"/api/open-loops/{loop_id}", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["title"] == "Run release checklist"

        deleted = await client.delete(f"/api/open-loops/{loop_id}", headers=headers)
        assert deleted.status_code == 204
        missing = await client.get(f"/api/open-loops/{loop_id}", headers=headers)
        assert missing.status_code == 404

    _cleanup(emails)


@pytest.mark.asyncio
async def test_goals_and_loops_are_cross_tenant_isolated():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, email_a = await _register(client, "goals-a")
        token_b, email_b = await _register(client, "goals-b")
        emails.extend([email_a, email_b])
        headers_a = {"Authorization": f"Bearer {token_a}"}
        headers_b = {"Authorization": f"Bearer {token_b}"}

        goal = (
            await client.post(
                "/api/goals",
                headers=headers_a,
                json={"title": "Private goal"},
            )
        ).json()
        loop = (
            await client.post(
                "/api/open-loops",
                headers=headers_a,
                json={
                    "goal_id": goal["id"],
                    "title": "Private loop",
                    "loop_type": "knowledge_gap",
                },
            )
        ).json()

        assert (await client.get(
            f"/api/goals/{goal['id']}",
            headers=headers_b,
        )).status_code == 404
        assert (await client.patch(
            f"/api/goals/{goal['id']}",
            headers=headers_b,
            json={"progress_pct": 99},
        )).status_code == 404
        assert (await client.delete(
            f"/api/goals/{goal['id']}",
            headers=headers_b,
        )).status_code == 404

        assert (await client.get(
            f"/api/open-loops/{loop['id']}",
            headers=headers_b,
        )).status_code == 404
        assert (await client.patch(
            f"/api/open-loops/{loop['id']}",
            headers=headers_b,
            json={"status": "completed"},
        )).status_code == 404
        assert (await client.delete(
            f"/api/open-loops/{loop['id']}",
            headers=headers_b,
        )).status_code == 404

        foreign_goal_create = await client.post(
            "/api/open-loops",
            headers=headers_b,
            json={
                "goal_id": goal["id"],
                "title": "Cross tenant relation",
                "loop_type": "deadline",
            },
        )
        assert foreign_goal_create.status_code == 404

    _cleanup(emails)
