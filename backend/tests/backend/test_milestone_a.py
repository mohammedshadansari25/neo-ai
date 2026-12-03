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
