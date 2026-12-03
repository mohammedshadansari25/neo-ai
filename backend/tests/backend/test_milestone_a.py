import uuid
from datetime import UTC, datetime

import pytest

from app.api.routes.memories import _serialize_memory
from app.core.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
)
from app.db.models import Memory, MemorySource


def test_circuit_breaker_transitions_closed_open_half_open_closed() -> None:
    now = [100.0]
    breaker = CircuitBreaker(
        "test",
        failure_threshold=2,
        reset_timeout_seconds=30.0,
        clock=lambda: now[0],
    )
    assert breaker.state == CircuitState.CLOSED

    def boom() -> None:
        raise RuntimeError("downstream error")

    with pytest.raises(RuntimeError):
        breaker.call_sync(boom)
    assert breaker.state == CircuitState.CLOSED

    with pytest.raises(RuntimeError):
        breaker.call_sync(boom)
    assert breaker.state == CircuitState.OPEN

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call_sync(lambda: "blocked")

    now[0] += 30.0
    assert breaker.state == CircuitState.HALF_OPEN

    # Probe failure re-opens circuit
    with pytest.raises(RuntimeError):
        breaker.call_sync(boom)
    assert breaker.state == CircuitState.OPEN

    now[0] += 30.0
    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker.call_sync(lambda: "ok") == "ok"
    assert breaker.state == CircuitState.CLOSED


def test_serialize_memory_populates_sources_and_provenance() -> None:
    user_id = uuid.uuid4()
    mem_id = uuid.uuid4()
    item_id = uuid.uuid4()
    now = datetime.now(UTC)

    memory = Memory(
        id=mem_id,
        user_id=user_id,
        memory_type="semantic",
        content="Captured architecture fact",
        embedding=[0.1] * 1536,
        valid_from=now,
        confidence=0.9,
        metadata_json={"source_type": "capture", "source_item_id": str(item_id)},
        created_at=now,
    )
    source = MemorySource(
        id=uuid.uuid4(),
        user_id=user_id,
        memory_id=mem_id,
        item_id=item_id,
        page_number=2,
        chunk_index=0,
        excerpt="Captured architecture fact",
        created_at=now,
    )

    resp = _serialize_memory(memory, sources=[source])
    assert resp.provenance is not None
    assert resp.provenance.source_type == "capture"
    assert resp.provenance.source_item_id == item_id
    assert len(resp.sources) == 1
    assert resp.sources[0].item_id == item_id
    assert resp.sources[0].page_number == 2
    assert resp.sources[0].excerpt == "Captured architecture fact"


def test_serialize_memory_defaults_to_manual_provenance() -> None:
    now = datetime.now(UTC)
    memory = Memory(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        memory_type="semantic",
        content="Manual note",
        embedding=[0.1] * 1536,
        valid_from=now,
        confidence=0.8,
        metadata_json={},
        created_at=now,
    )
    resp = _serialize_memory(memory)
    assert resp.provenance is not None
    assert resp.provenance.source_type == "manual"
    assert resp.provenance.source_item_id is None
    assert resp.sources == []


@pytest.mark.asyncio
async def test_reap_stale_agent_runs_marks_failed_and_traces() -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.db.models import AgentRun, AgentTrace
    from app.services.agent_graph import reap_stale_agent_runs

    stale_run = AgentRun(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        thread_id="thread-stale-1",
        workflow_name="day5_agent",
        status="running",
    )
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [stale_run]

    db = AsyncMock()
    db.execute = AsyncMock(return_value=mock_result)
    db.add = MagicMock()
    db.commit = AsyncMock()

    reaped = await reap_stale_agent_runs(db, timeout_seconds=60)
    assert reaped == 1
    assert stale_run.status == "failed"
    assert stale_run.error_message is not None
    assert "60s" in stale_run.error_message
    db.add.assert_called_once()
    added_trace = db.add.call_args.args[0]
    assert isinstance(added_trace, AgentTrace)
    assert added_trace.step_name == "stale_run_reaper"
    assert added_trace.status == "failed"
    db.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_review_captured_item_approve_and_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.api.routes.capture import review_captured_item
    from app.db.models import CapturedItem, User
    from app.schemas.capture import CaptureReviewMemoryInput, CaptureReviewRequest

    user = User(id=uuid.uuid4(), email="u@example.com", hashed_password="x")
    item = CapturedItem(
        id=uuid.uuid4(),
        user_id=user.id,
        source_type="text",
        content_hash="a" * 64,
        extraction_status="needs_review",
        extracted_json={"text": "raw", "memories": [{"content": "low conf", "confidence": 0.5}]},
    )

    db = AsyncMock()
    db.scalar = AsyncMock(return_value=item)
    db.commit = AsyncMock()

    delayed = MagicMock()
    delayed.id = "celery-review-1"
    monkeypatch.setattr("app.api.routes.capture.extract_item_task.delay", MagicMock(return_value=delayed))

    approved_resp = await review_captured_item(
        item_id=item.id,
        body=CaptureReviewRequest(
            approved=True,
            memories=[CaptureReviewMemoryInput(content="verified fact", confidence=0.6)],
        ),
        current_user=user,
        db=db,
    )
    assert approved_resp.extraction_status.value == "queued"
    assert approved_resp.celery_task_id == "celery-review-1"
    assert item.confidence_score == 1.0
    assert item.extracted_json["memories"][0]["confidence"] == 1.0

    item.extraction_status = "needs_review"
    rejected_resp = await review_captured_item(
        item_id=item.id,
        body=CaptureReviewRequest(approved=False),
        current_user=user,
        db=db,
    )
    assert rejected_resp.extraction_status.value == "failed"
    assert rejected_resp.celery_task_id is None


def test_ocr_page_image_placeholder_and_vision_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from app.worker.extraction import _ocr_page_image

    monkeypatch.setattr(
        "app.worker.extraction.get_settings",
        lambda: SimpleNamespace(OPENAI_API_KEY="sk-placeholder", VISION_MODEL="gpt-4o-mini"),
    )
    assert _ocr_page_image(b"png", 1, 800, 600) == "[scanned_page:1:800x600]"

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OCR extracted text"))]
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = fake_resp
    monkeypatch.setattr(
        "app.worker.extraction.get_settings",
        lambda: SimpleNamespace(OPENAI_API_KEY="sk-live-test", VISION_MODEL="gpt-4o-mini"),
    )
    monkeypatch.setattr("app.worker.extraction.OpenAI", MagicMock(return_value=fake_client))
    assert _ocr_page_image(b"png", 1, 800, 600) == "OCR extracted text"


def test_sse_format_message_and_replay_helper() -> None:
    from app.api.routes.events import _format_sse_message

    msg_id, formatted = _format_sse_message(
        "1700000000000-0",
        {"payload": '{"event": "capture.done", "item_id": "abc"}'},
    )
    assert msg_id == "1700000000000-0"
    assert "id: 1700000000000-0\n" in formatted
    assert "event: capture.done\n" in formatted

    bad_id, bad_fmt = _format_sse_message("bad\nid", {"payload": "{}"})
    assert bad_id is None
    assert "event: error\n" in bad_fmt


@pytest.mark.asyncio
async def test_agent_trace_records_model_tokens_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from app.db.models import AgentTrace
    from app.services.agent_graph import _trace

    added: list[AgentTrace] = []
    mock_session = AsyncMock()
    mock_session.add = lambda obj: added.append(obj)
    mock_session.commit = AsyncMock()

    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=mock_session)
    cm.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr("app.services.agent_graph.AsyncSessionLocal", lambda: cm)

    await _trace(
        user_id=uuid.uuid4(),
        thread_id="thread-cost-1",
        step_name="synthesis_planning",
        status="success",
        model_used="gpt-4o-mini",
        tokens_in=1000,
        tokens_out=500,
        latency_ms=120,
    )
    assert len(added) == 1
    trace = added[0]
    assert trace.model_used == "gpt-4o-mini"
    assert trace.tokens_in == 1000
    assert trace.tokens_out == 500
    assert trace.cost_usd is not None and trace.cost_usd > 0
    assert trace.latency_ms == 120
