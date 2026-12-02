import json
import math
import uuid

import httpx
import pytest
from redis.exceptions import RedisError
from sqlalchemy import delete
from sqlalchemy.exc import SQLAlchemyError

from app.config import get_settings
from app.db.models import Goal, Memory, User
from app.db.session import AsyncSessionLocal, SyncSessionLocal
from app.main import app
from app.services.embedder import EmbeddingError
from app.services.rag import cosine_similarity, deduplicate, hybrid_search


async def _register(
    client: httpx.AsyncClient,
    prefix: str,
) -> tuple[str, str, uuid.UUID]:
    email = f"{prefix}-{uuid.uuid4().hex}@example.com"
    response = await client.post(
        "/api/auth/register",
        json={"email": email, "password": "RetrievalPass1!"},
    )
    assert response.status_code == 201
    data = response.json()
    return (
        data["access_token"],
        email,
        uuid.UUID(data["user"]["id"]),
    )


def _cleanup_users(emails: list[str]) -> None:
    with SyncSessionLocal.begin() as session:
        session.execute(delete(User).where(User.email.in_(emails)))


def _embedding() -> list[float]:
    return [1.0] + [0.0] * (get_settings().EMBEDDING_DIM - 1)


@pytest.mark.asyncio
async def test_memory_search_rejects_empty_and_whitespace_queries(monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_ENABLED", False)
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        token, email, _user_id = await _register(client, "empty-query")
        emails.append(email)
        headers = {"Authorization": f"Bearer {token}"}

        for query in ("", " \t\n "):
            response = await client.post(
                "/api/memories/search",
                headers=headers,
                json={"query": query},
            )
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "validation_error"
            assert any(
                detail["loc"][-1] == "query"
                for detail in response.json()["error"]["details"]
            )

        blank_prompt = await client.post(
            "/api/agent/start",
            headers=headers,
            json={"prompt": " \t\n "},
        )
        assert blank_prompt.status_code == 422
        assert blank_prompt.json()["error"]["code"] == "validation_error"

    _cleanup_users(emails)


@pytest.mark.asyncio
async def test_search_uses_fts_fallback_and_excludes_superseded_and_foreign_memories(
    monkeypatch,
):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_ENABLED", False)
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        owner_token, owner_email, owner_id = await _register(client, "retrieval-owner")
        other_token, other_email, other_id = await _register(client, "retrieval-other")
        emails.extend([owner_email, other_email])

        active_id = uuid.uuid4()
        superseded_id = uuid.uuid4()
        foreign_id = uuid.uuid4()
        with SyncSessionLocal.begin() as session:
            session.add_all(
                [
                    Memory(
                        id=active_id,
                        user_id=owner_id,
                        memory_type="semantic",
                        content="Owner active retrieval marker",
                        embedding=_embedding(),
                        confidence=0.9,
                        metadata_json={},
                    ),
                    Memory(
                        id=superseded_id,
                        user_id=owner_id,
                        memory_type="semantic",
                        content="Owner superseded retrieval marker",
                        embedding=_embedding(),
                        confidence=0.8,
                        metadata_json={},
                    ),
                    Memory(
                        id=foreign_id,
                        user_id=other_id,
                        memory_type="semantic",
                        content="Foreign retrieval marker",
                        embedding=_embedding(),
                        confidence=0.9,
                        metadata_json={},
                    ),
                ]
            )
            session.flush()
            superseded = session.get(Memory, superseded_id)
            assert superseded is not None
            superseded.superseded_by = active_id

        embed_calls = 0

        async def malformed_embedding(_query: str) -> list[float]:
            nonlocal embed_calls
            embed_calls += 1
            if embed_calls == 1:
                return []
            raise EmbeddingError("Invalid embedding response")

        monkeypatch.setattr(
            "app.api.routes.memories.embed_text",
            malformed_embedding,
        )
        owner_headers = {"Authorization": f"Bearer {owner_token}"}
        other_headers = {"Authorization": f"Bearer {other_token}"}

        owner_search = await client.post(
            "/api/memories/search",
            headers=owner_headers,
            json={"query": "retrieval marker"},
        )
        other_search = await client.post(
            "/api/memories/search",
            headers=other_headers,
            json={"query": "retrieval marker"},
        )
        async with AsyncSessionLocal() as db:
            execute = db.execute

            async def fail_vector_query(statement, *args, **kwargs):
                if "<=>" in str(statement):
                    raise SQLAlchemyError("vector query unavailable")
                return await execute(statement, *args, **kwargs)

            monkeypatch.setattr(db, "execute", fail_vector_query)
            vector_fallback = await hybrid_search(
                db=db,
                user_id=owner_id,
                query="retrieval marker",
                query_embedding=_embedding(),
            )
        owner_list = await client.get("/api/memories", headers=owner_headers)
        foreign_detail = await client.get(
            f"/api/memories/{foreign_id}",
            headers=owner_headers,
        )

        assert owner_search.status_code == 200
        assert {item["id"] for item in owner_search.json()["results"]} == {
            str(active_id)
        }
        assert other_search.status_code == 200
        assert {item["id"] for item in other_search.json()["results"]} == {
            str(foreign_id)
        }
        assert {str(memory.id) for memory in vector_fallback} == {
            str(active_id)
        }
        assert {item["id"] for item in owner_list.json()} == {str(active_id)}
        assert foreign_detail.status_code == 404

    _cleanup_users(emails)


def test_similarity_and_deduplication_ignore_malformed_embeddings():
    assert cosine_similarity([math.nan], [1.0]) == 0.0
    assert cosine_similarity([1.0, "invalid"], [1.0, 0.0]) == 0.0
    assert len(
        deduplicate(
            [
                {"id": "malformed", "embedding": [math.inf]},
                {"id": "valid", "embedding": [1.0]},
            ]
        )
    ) == 2


@pytest.mark.asyncio
async def test_hybrid_search_short_circuits_whitespace_queries():
    async with AsyncSessionLocal() as db:
        results = await hybrid_search(
            db=db,
            user_id=uuid.uuid4(),
            query=" \t\n ",
            query_embedding=None,
        )

    assert results == []


@pytest.mark.asyncio
async def test_agent_retrieval_falls_back_when_embedding_is_unavailable(monkeypatch):
    from app.services import agent_graph

    captured: dict[str, object] = {}

    async def unavailable_embedding(_prompt: str) -> list[float]:
        raise EmbeddingError("Malformed embedding response")

    async def full_text_search(**kwargs):
        captured.update(kwargs)
        return []

    async def no_trace(**_kwargs):
        return None

    class _AsyncSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, _exc_type, _exc, _traceback):
            return None

    monkeypatch.setattr(agent_graph, "embed_text", unavailable_embedding)
    monkeypatch.setattr(agent_graph, "hybrid_search", full_text_search)
    monkeypatch.setattr(agent_graph, "_trace", no_trace)
    monkeypatch.setattr(agent_graph, "AsyncSessionLocal", _AsyncSession)

    result = await agent_graph.node_memory_retrieval(
        {
            "user_id": str(uuid.uuid4()),
            "thread_id": "retrieval-fallback",
            "prompt": "find matching memories",
        }
    )

    assert captured["query_embedding"] is None
    assert result["retrieved_memories"] == []


@pytest.mark.asyncio
async def test_agent_runs_and_sse_streams_are_user_scoped(monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_ENABLED", False)
    transport = httpx.ASGITransport(app=app)
    emails: list[str] = []

    class _TenantRedis:
        def __init__(self) -> None:
            self.calls = 0

        async def xread(self, streams, **_kwargs):
            stream_key = next(iter(streams))
            if self.calls == 2:
                raise RedisError("simulated stream termination")
            call_index = self.calls
            self.calls += 1
            if call_index == 1:
                return [(stream_key, [("2-0", {"payload": "[]"})])]
            stream_user_id = stream_key.rsplit(":", maxsplit=1)[-1]
            payload = json.dumps(
                {"event": "private.test", "user_id": stream_user_id}
            )
            return [(stream_key, [("1-0", {"payload": payload})])]

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(
        "app.api.routes.events.Redis.from_url",
        staticmethod(lambda *_args, **_kwargs: _TenantRedis()),
    )

    async def finish_without_interrupt(_run, _prompt, _action):
        return {"state_version": 4}

    monkeypatch.setattr(
        "app.api.routes.agent._invoke_initial",
        finish_without_interrupt,
    )

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as client:
        owner_token, owner_email, owner_id = await _register(client, "agent-owner")
        other_token, other_email, other_id = await _register(client, "agent-other")
        emails.extend([owner_email, other_email])
        owner_headers = {"Authorization": f"Bearer {owner_token}"}
        other_headers = {"Authorization": f"Bearer {other_token}"}

        foreign_goal_id = uuid.uuid4()
        with SyncSessionLocal.begin() as session:
            session.add(
                Goal(
                    id=foreign_goal_id,
                    user_id=other_id,
                    title="Other user's private goal",
                )
            )
        foreign_goal_run = await client.post(
            "/api/agent/start",
            headers=owner_headers,
            json={
                "prompt": "Work on this goal",
                "goal_id": str(foreign_goal_id),
            },
        )
        assert foreign_goal_run.status_code == 404

        thread_id = f"private-{uuid.uuid4()}"
        started = await client.post(
            "/api/agent/start",
            headers=owner_headers,
            json={"prompt": "Inspect my notes", "thread_id": thread_id},
        )
        assert started.status_code == 201

        owner_run = await client.get(
            f"/api/agent/{thread_id}",
            headers=owner_headers,
        )
        foreign_run = await client.get(
            f"/api/agent/{thread_id}",
            headers=other_headers,
        )
        assert owner_run.status_code == 200
        assert owner_run.json()["thread_id"] == thread_id
        assert owner_run.json()["status"] == "completed"
        assert foreign_run.status_code == 404

        owner_stream = await client.get("/api/events/stream", headers=owner_headers)
        other_stream = await client.get("/api/events/stream", headers=other_headers)
        assert owner_stream.status_code == 200
        assert f'"user_id": "{owner_id}"' in owner_stream.text
        assert str(other_id) not in owner_stream.text
        assert other_stream.status_code == 200
        assert f'"user_id": "{other_id}"' in other_stream.text
        assert str(owner_id) not in other_stream.text
        assert "invalid_event_payload" in owner_stream.text
        assert "event_stream_unavailable" in owner_stream.text

    _cleanup_users(emails)
