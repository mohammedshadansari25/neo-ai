import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.db.models import Goal, OpenLoop
from app.main import app
from app.services.proactive import (
    build_dashboard_briefing,
    evaluate_post_capture_triggers,
    reset_proactive_scan_cache,
    run_proactive_scan,
)


def test_evaluate_post_capture_triggers_idempotent_on_retry() -> None:
    user_id = str(uuid.uuid4())
    item_id = str(uuid.uuid4())
    loop_id = uuid.uuid4()

    session = MagicMock()
    session.scalar.return_value = uuid.UUID(item_id)

    first_exec = MagicMock()
    first_exec.scalar_one_or_none.return_value = loop_id
    retry_exec = MagicMock()
    retry_exec.scalar_one_or_none.return_value = None
    session.execute.side_effect = [first_exec, retry_exec]

    emitted: list[tuple[str, dict[str, object]]] = []

    def fake_publish(event_name: str, **kwargs: object) -> None:
        emitted.append((event_name, kwargs))

    memories = [{"content": "TODO: Follow up with security team before Friday deadline."}]

    first_res = evaluate_post_capture_triggers(
        session,
        item_id=item_id,
        user_id=user_id,
        memories=memories,
        publish=fake_publish,
    )
    assert first_res == {"created": 1, "skipped": 0}
    assert len(emitted) == 2
    assert {e[0] for e in emitted} == {"open_loop_created", "proactive_trigger"}

    # Retry on same item/memory must not create duplicate loop or duplicate SSE events
    retry_res = evaluate_post_capture_triggers(
        session,
        item_id=item_id,
        user_id=user_id,
        memories=memories,
        publish=fake_publish,
    )
    assert retry_res == {"created": 0, "skipped": 1}
    assert len(emitted) == 2


def test_hourly_scanner_detects_48h_deadlines_and_72h_stalled_goals_without_duplicates() -> None:
    reset_proactive_scan_cache()
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    user_id = uuid.uuid4()

    due_soon_loop = OpenLoop(
        id=uuid.uuid4(),
        user_id=user_id,
        title="Submit Q4 audit report",
        loop_type="deadline",
        status="detected",
        priority_score=0.9,
        due_at=now + timedelta(hours=12),
        created_at=now - timedelta(days=1),
        updated_at=now - timedelta(days=1),
    )
    stalled_goal = Goal(
        id=uuid.uuid4(),
        user_id=user_id,
        title="Finish Neo AI V1.1 Evals",
        status="active",
        progress_pct=40,
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(hours=80),
    )

    session = MagicMock()
    session.scalars.side_effect = [
        [due_soon_loop],
        [stalled_goal],
        [due_soon_loop],
        [stalled_goal],
    ]

    dispatched: list[tuple[str, dict[str, object]]] = []
    res1 = run_proactive_scan(
        session,
        now=now,
        publish_callback=lambda uid, payload: dispatched.append((uid, payload)),
    )
    assert res1 == {
        "deadlines_alerted": 1,
        "stalled_goals_alerted": 1,
        "deduplicated": 0,
    }
    assert len(dispatched) == 2
    assert {p["trigger_kind"] for _u, p in dispatched} == {
        "deadline_48h",
        "stalled_goal_72h",
    }

    # Immediate second scan in the same hourly window must deduplicate both alerts
    res2 = run_proactive_scan(
        session,
        now=now + timedelta(minutes=15),
        publish_callback=lambda uid, payload: dispatched.append((uid, payload)),
    )
    assert res2 == {
        "deadlines_alerted": 0,
        "stalled_goals_alerted": 0,
        "deduplicated": 2,
    }
    assert len(dispatched) == 2


@pytest.mark.asyncio
async def test_dashboard_briefing_auth_and_tenant_isolation() -> None:
    # 1. Unauthenticated request must be rejected (401/403)
    client = TestClient(app)
    unauth = client.get("/api/dashboard/briefing")
    assert unauth.status_code in (401, 403)

    # 2. User-scoped briefing returns only that user's data & counts
    user_a = uuid.uuid4()
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    loop_a = OpenLoop(
        id=uuid.uuid4(),
        user_id=user_a,
        title="User A 24h Deadline",
        loop_type="deadline",
        status="detected",
        priority_score=0.85,
        due_at=now + timedelta(hours=24),
        created_at=now,
        updated_at=now,
    )
    goal_a = Goal(
        id=uuid.uuid4(),
        user_id=user_a,
        title="User A Stalled Goal",
        status="active",
        progress_pct=20,
        created_at=now - timedelta(days=5),
        updated_at=now - timedelta(hours=96),
    )

    def _scalar_result(items: list[object]) -> MagicMock:
        res = MagicMock()
        res.scalars.return_value.all.return_value = items
        return res

    db = AsyncMock()
    db.execute = AsyncMock(
        side_effect=[
            _scalar_result([loop_a]),
            _scalar_result([goal_a]),
            _scalar_result([loop_a]),
        ]
    )
    db.scalar = AsyncMock(side_effect=[4, 2, 1])

    briefing = await build_dashboard_briefing(db, user_id=user_a, now=now)
    assert briefing.counts.active_memories == 4
    assert briefing.counts.active_goals == 2
    assert briefing.counts.open_loops == 1
    assert briefing.counts.upcoming_deadlines == 1
    assert briefing.counts.stalled_goals == 1
    assert [d.title for d in briefing.upcoming_deadlines] == ["User A 24h Deadline"]
    assert [g.title for g in briefing.stalled_goals] == ["User A Stalled Goal"]

    # Every SQL statement executed must filter by user_a
    assert db.execute.await_count == 3
    for call in db.execute.await_args_list:
        stmt_str = str(call.args[0])
        assert "user_id" in stmt_str
