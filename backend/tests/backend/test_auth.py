import uuid

import httpx
import pytest
from sqlalchemy import insert, text

from app.db.models import (
    EMBEDDING_DIM,
    AgentRun,
    CapturedItem,
    Goal,
    Memory,
    OpenLoop,
)
from app.db.session import async_engine
from app.main import app


async def _register_user(
    client: httpx.AsyncClient, prefix: str
) -> tuple[str, str, str]:
    email = f"{prefix}-{uuid.uuid4().hex[:10]}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert response.status_code == 201
    result = response.json()
    return result["access_token"], result["user"]["id"], email


async def _seed_user_records(user_id: str, prefix: str, copies: int) -> None:
    user_uuid = uuid.UUID(user_id)
    async with async_engine.begin() as conn:
        for index in range(copies):
            await conn.execute(
                insert(CapturedItem).values(
                    user_id=user_uuid,
                    source_type="text",
                    content_hash=f"{prefix}-capture-{index}",
                )
            )
            active_memory_id = await conn.scalar(
                insert(Memory)
                .values(
                    user_id=user_uuid,
                    memory_type="semantic",
                    content=f"{prefix} memory {index}",
                    embedding=[1.0] + [0.0] * (EMBEDDING_DIM - 1),
                )
                .returning(Memory.id)
            )
            await conn.execute(
                insert(Memory).values(
                    user_id=user_uuid,
                    memory_type="semantic",
                    content=f"{prefix} superseded memory {index}",
                    embedding=[1.0] + [0.0] * (EMBEDDING_DIM - 1),
                    superseded_by=active_memory_id,
                )
            )
            await conn.execute(
                insert(Goal).values(
                    user_id=user_uuid,
                    title=f"{prefix} goal {index}",
                    status="active",
                )
            )
            await conn.execute(
                insert(Goal).values(
                    user_id=user_uuid,
                    title=f"{prefix} stalled goal {index}",
                    status="stalled",
                )
            )
            await conn.execute(
                insert(OpenLoop).values(
                    user_id=user_uuid,
                    title=f"{prefix} loop {index}",
                    loop_type="unfinished_task",
                    status="detected",
                )
            )
            await conn.execute(
                insert(AgentRun).values(
                    user_id=user_uuid,
                    thread_id=f"{prefix}-{uuid.uuid4().hex}",
                    workflow_name="test-workflow",
                )
            )


@pytest.mark.asyncio
async def test_auth_lifecycle_and_health():
    email = f"neo-{uuid.uuid4().hex[:10]}@example.com"
    password = "StrongPassword123!"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Health endpoints
        live = await client.get("/health/live")
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}

        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"postgres": "ok", "redis": "ok"}

        # 2. Register
        reg = await client.post("/api/auth/register", json={"email": email, "password": password})
        assert reg.status_code == 201
        reg_body = reg.json()
        assert reg_body["token_type"] == "bearer"
        assert reg_body["user"]["email"] == email
        access_token = reg_body["access_token"]
        assert "neo_refresh" in client.cookies

        # Duplicate register -> 409
        dup = await client.post("/api/auth/register", json={"email": email, "password": password})
        assert dup.status_code == 409

        # 3. /api/me protected
        me_unauth = await client.get("/api/me")
        assert me_unauth.status_code == 401

        me_ok = await client.get("/api/me", headers={"Authorization": f"Bearer {access_token}"})
        assert me_ok.status_code == 200
        assert me_ok.json()["email"] == email

        # 4. Login (wrong password -> 401, right password -> 200)
        bad_login = await client.post("/api/auth/login", json={"email": email, "password": "wrongpass"})
        assert bad_login.status_code == 401

        good_login = await client.post("/api/auth/login", json={"email": email, "password": password})
        assert good_login.status_code == 200
        old_refresh = client.cookies.get("neo_refresh")
        assert old_refresh is not None

        # 5. Refresh rotation
        refreshed = await client.post("/api/auth/refresh")
        assert refreshed.status_code == 200
        new_refresh = client.cookies.get("neo_refresh")
        assert new_refresh is not None and new_refresh != old_refresh

        # Replaying old revoked refresh token -> 401
        client.cookies.set("neo_refresh", old_refresh)
        replay = await client.post("/api/auth/refresh")
        assert replay.status_code == 401

        # 6. Logout revokes active refresh token
        client.cookies.set("neo_refresh", new_refresh)
        logged_out = await client.post("/api/auth/logout")
        assert logged_out.status_code == 200
        assert logged_out.json() == {"ok": True}

    # Cleanup test user
    async with async_engine.begin() as conn:
        await conn.execute(text("DELETE FROM users WHERE email = :email"), {"email": email})


@pytest.mark.asyncio
async def test_auth_me_summary_counts_are_user_scoped():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, user_id_a, email_a = await _register_user(client, "summary-a")
        _token_b, user_id_b, email_b = await _register_user(client, "summary-b")
        emails.extend([email_a, email_b])
        await _seed_user_records(user_id_a, "summary-a", 1)
        await _seed_user_records(user_id_b, "summary-b", 2)

        response = await client.get(
            "/api/auth/me/summary",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert response.status_code == 200
        summary = response.json()
        assert summary["id"] == user_id_a
        assert summary["email"] == email_a
        assert summary["created_at"]
        assert summary["active_memories"] == 1
        assert summary["captured_items"] == 1
        assert summary["open_loops"] == 1
        assert summary["active_goals"] == 1
        assert summary["agent_runs"] == 1
        assert user_id_b != summary["id"]

    async with async_engine.begin() as conn:
        await conn.execute(
            text("DELETE FROM users WHERE email IN (:email_a, :email_b)"),
            {"email_a": emails[0], "email_b": emails[1]},
        )


@pytest.mark.asyncio
async def test_auth_me_export_contains_only_user_active_memories_goals_and_loops():
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        token_a, user_id_a, email_a = await _register_user(client, "export-a")
        _token_b, user_id_b, email_b = await _register_user(client, "export-b")
        emails.extend([email_a, email_b])
        await _seed_user_records(user_id_a, "export-a", 1)
        await _seed_user_records(user_id_b, "export-b", 2)

        response = await client.get(
            "/api/auth/me/export",
            headers={"Authorization": f"Bearer {token_a}"},
        )
        assert response.status_code == 200
        snapshot = response.json()
        assert snapshot["profile"]["id"] == user_id_a
        assert snapshot["profile"]["email"] == email_a
        assert [memory["content"] for memory in snapshot["memories"]] == [
            "export-a memory 0"
        ]
        assert [goal["title"] for goal in snapshot["goals"]] == [
            "export-a goal 0",
            "export-a stalled goal 0",
        ]
        assert [loop["title"] for loop in snapshot["open_loops"]] == [
            "export-a loop 0"
        ]
        assert not any(
            "superseded" in memory["content"] for memory in snapshot["memories"]
        )
        assert not any(
            "export-b" in str(record)
            for key in ("memories", "goals", "open_loops")
            for record in snapshot[key]
        )
        assert user_id_b != snapshot["profile"]["id"]

    async with async_engine.begin() as conn:
        await conn.execute(
            text("DELETE FROM users WHERE email IN (:email_a, :email_b)"),
            {"email_a": emails[0], "email_b": emails[1]},
        )
