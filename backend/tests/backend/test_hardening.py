import asyncio
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
import pytest
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from app import main
from app.config import get_settings
from app.core.middleware import LoopLocalRedis
from app.main import app


def test_loop_local_redis_recreates_client_for_each_event_loop(monkeypatch):
    clients = []

    class _StubRedis:
        closed = False

        async def ping(self):
            return True

        async def aclose(self):
            self.closed = True

    def create_client(_url, **_kwargs):
        client = _StubRedis()
        clients.append(client)
        return client

    monkeypatch.setattr(Redis, "from_url", staticmethod(create_client))
    redis_client = LoopLocalRedis("redis://test")

    asyncio.run(redis_client.ping())
    asyncio.run(redis_client.ping())

    assert len(clients) == 2
    assert clients[0].closed
    assert not clients[1].closed

    asyncio.run(redis_client.aclose())
    assert clients[1].closed


@pytest.mark.asyncio
async def test_request_id_is_propagated_or_generated():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        propagated = await client.get(
            "/health/live",
            headers={"X-Request-ID": "client-request-123"},
        )
        assert propagated.status_code == 200
        assert propagated.headers["X-Request-ID"] == "client-request-123"

        generated = await client.get("/health/live")
        assert generated.status_code == 200
        uuid.UUID(generated.headers["X-Request-ID"])


@pytest.mark.asyncio
async def test_api_rate_limit_returns_retry_after(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    monkeypatch.setattr(settings, "RATE_LIMIT_REQUESTS", 1)
    monkeypatch.setattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60)
    transport = httpx.ASGITransport(
        app=app,
        client=(f"rate-limit-{uuid.uuid4().hex}", 12345),
    )
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        accepted = await client.post(
            "/api/spikes/contract-check",
            json={"payload": {"kind": "text", "text": "valid payload"}},
        )
        limited = await client.post(
            "/api/spikes/contract-check",
            headers={"X-Request-ID": "limited-request"},
            json={"payload": {"kind": "text", "text": "valid payload"}},
        )

    assert accepted.status_code == 200
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.headers["X-Request-ID"] == "limited-request"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RedisError, RuntimeError, OSError])
async def test_api_rate_limit_fails_open_when_redis_is_unavailable(
    monkeypatch,
    error_type,
):
    settings = get_settings()
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)

    class _UnavailableRedis:
        async def eval(self, script, numkeys, key, window):
            assert script
            assert numkeys == 1
            assert key.startswith("neo:rate-limit:")
            assert int(window) >= 1
            raise error_type("redis unavailable")

    monkeypatch.setattr(main.redis_client, "eval", _UnavailableRedis().eval)

    transport = httpx.ASGITransport(
        app=app,
        client=(f"rate-limit-fail-open-{uuid.uuid4().hex}", 12345),
    )
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        first = await client.post(
            "/api/spikes/contract-check",
            json={"payload": {"kind": "text", "text": "valid payload"}},
        )
        second = await client.post(
            "/api/spikes/contract-check",
            json={"payload": {"kind": "text", "text": "valid payload"}},
        )

    assert first.status_code == 200
    assert second.status_code == 200


class _UnavailableSession:
    async def execute(self, statement: object) -> None:
        assert str(statement) == "SELECT 1"
        raise SQLAlchemyError("database unavailable")


@asynccontextmanager
async def _unavailable_session() -> AsyncGenerator[_UnavailableSession, None]:
    yield _UnavailableSession()


@pytest.mark.asyncio
async def test_readiness_reports_dependency_status(monkeypatch):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        ready = await client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json() == {"postgres": "ok", "redis": "ok"}

        monkeypatch.setattr(main, "AsyncSessionLocal", _unavailable_session)
        postgres_down = await client.get("/health/ready")
        assert postgres_down.status_code == 503
        assert postgres_down.json()["error"]["message"] == "postgres_unavailable"

        monkeypatch.undo()

        class _UnavailableRedis:
            async def ping(self):
                raise RedisError("redis unavailable")

        monkeypatch.setattr(main.redis_client, "ping", _UnavailableRedis().ping)
        redis_down = await client.get("/health/ready")
        assert redis_down.status_code == 503
        assert redis_down.json()["error"]["message"] == "redis_unavailable"
