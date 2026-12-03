from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.db.models import CapturedItem, Goal, Memory, OpenLoop
from app.schemas.dashboard import (
    BriefingCounts,
    BriefingDeadlineItem,
    BriefingGoalItem,
    DashboardBriefingResponse,
)

_DEADLINE_KEYWORDS = (
    "deadline",
    "due by",
    "due on",
    "by tomorrow",
    "submit by",
    "before friday",
    "expires on",
)
_TASK_KEYWORDS = (
    "todo",
    "to-do",
    "follow up",
    "follow-up",
    "action item",
    "need to",
    "must ",
    "remind me",
    "schedule ",
)
_GAP_KEYWORDS = (
    "research",
    "investigate",
    "figure out",
    "need to learn",
)

# In-memory fallback dedup cache when redis_client is omitted in unit tests
_LOCAL_SCAN_DEDUP: set[str] = set()


def reset_proactive_scan_cache() -> None:
    _LOCAL_SCAN_DEDUP.clear()


def proactive_loop_id(
    user_id: uuid.UUID | str,
    item_id: uuid.UUID | str,
    loop_type: str,
    title: str,
) -> uuid.UUID:
    return uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"neo-ai-proactive-loop:{user_id}:{item_id}:{loop_type}:{title.strip().lower()}",
    )


def proactive_dedup_key(
    user_id: uuid.UUID | str,
    kind: str,
    entity_id: uuid.UUID | str,
    window_bucket: str,
) -> str:
    raw = f"{user_id}:{kind}:{entity_id}:{window_bucket}"
    return hashlib.sha256(raw.encode()).hexdigest()


def detect_actionable_triggers(memories: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract deterministic actionable follow-ups from extracted memories."""
    triggers: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for mem in memories:
        content = getattr(mem, "content", None)
        if content is None and isinstance(mem, dict):
            content = mem.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        lowered = content.lower()
        loop_type: str | None = None
        priority = 0.7
        if any(kw in lowered for kw in _DEADLINE_KEYWORDS):
            loop_type = "deadline"
            priority = 0.85
        elif any(kw in lowered for kw in _TASK_KEYWORDS):
            loop_type = "unfinished_task"
            priority = 0.75
        elif any(kw in lowered for kw in _GAP_KEYWORDS):
            loop_type = "knowledge_gap"
            priority = 0.65

        if loop_type is None:
            continue

        title = content.strip().splitlines()[0][:400]
        norm = title.lower()
        if norm in seen_titles:
            continue
        seen_titles.add(norm)
        triggers.append(
            {
                "title": title,
                "description": content.strip()[:2000],
                "loop_type": loop_type,
                "priority_score": priority,
            }
        )
    return triggers


def evaluate_post_capture_triggers(
    session: Session,
    *,
    item_id: str,
    user_id: str,
    memories: Sequence[Any],
    publish: Callable[..., None] | None = None,
) -> dict[str, int]:
    """Create idempotent OpenLoop rows + emit SSE events for actionable captures."""
    user_uuid = uuid.UUID(user_id)
    item_uuid = uuid.UUID(item_id)

    owned = session.scalar(
        select(CapturedItem.id).where(
            CapturedItem.id == item_uuid,
            CapturedItem.user_id == user_uuid,
        )
    )
    if owned is None:
        raise ValueError("Captured item not found for user")

    triggers = detect_actionable_triggers(memories)
    created = 0
    skipped = 0

    for trig in triggers:
        loop_id = proactive_loop_id(user_uuid, item_uuid, trig["loop_type"], trig["title"])
        dedup_key = proactive_dedup_key(
            user_uuid,
            f"post_capture:{trig['loop_type']}",
            item_uuid,
            trig["title"].lower(),
        )
        inserted_id = session.execute(
            pg_insert(OpenLoop)
            .values(
                id=loop_id,
                user_id=user_uuid,
                source_item_id=item_uuid,
                title=trig["title"],
                description=trig["description"],
                loop_type=trig["loop_type"],
                status="detected",
                priority_score=trig["priority_score"],
                proposed_tool_payload={
                    "trigger": "post_capture",
                    "dedup_key": dedup_key,
                },
            )
            .on_conflict_do_nothing(index_elements=[OpenLoop.id])
            .returning(OpenLoop.id)
        ).scalar_one_or_none()

        if inserted_id is None:
            skipped += 1
            continue

        created += 1
        if publish is not None:
            publish(
                "open_loop_created",
                loop_id=str(inserted_id),
                loop_type=trig["loop_type"],
                title=trig["title"][:200],
                dedup_key=dedup_key,
            )
            publish(
                "proactive_trigger",
                trigger_kind="post_capture",
                loop_id=str(inserted_id),
                title=trig["title"][:200],
                dedup_key=dedup_key,
            )

    return {"created": created, "skipped": skipped}


def _claim_scan_window(redis_client: Any | None, dedup_key: str) -> bool:
    if redis_client is not None:
        return bool(
            redis_client.set(f"neo:proactive:sent:{dedup_key}", "1", ex=7200, nx=True)
        )
    if dedup_key in _LOCAL_SCAN_DEDUP:
        return False
    _LOCAL_SCAN_DEDUP.add(dedup_key)
    return True


def _emit_scan_event(
    redis_client: Any | None,
    user_id: str,
    payload: dict[str, Any],
) -> None:
    if redis_client is None:
        return
    redis_client.xadd(
        f"neo:events:{user_id}",
        {"payload": json.dumps(payload)},
        maxlen=1000,
        approximate=True,
    )


def run_proactive_scan(
    session: Session,
    *,
    redis_client: Any | None = None,
    now: datetime | None = None,
    publish_callback: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, int]:
    """Scan all users for <=48h deadlines and >=72h stalled goals with hourly dedup."""
    current_time = now or datetime.now(UTC)
    window_bucket = current_time.strftime("%Y-%m-%dT%H")
    deadline_cutoff = current_time + timedelta(hours=48)
    stalled_cutoff = current_time - timedelta(hours=72)

    deadlines = list(
        session.scalars(
            select(OpenLoop).where(
                OpenLoop.status.in_(["detected", "pending_approval", "scheduled"]),
                OpenLoop.due_at.is_not(None),
                OpenLoop.due_at >= current_time,
                OpenLoop.due_at <= deadline_cutoff,
            )
        )
    )
    stalled_goals = list(
        session.scalars(
            select(Goal).where(
                Goal.status == "active",
                Goal.updated_at <= stalled_cutoff,
            )
        )
    )

    deadlines_alerted = 0
    stalled_alerted = 0
    deduplicated = 0

    def _dispatch(uid: str, event_payload: dict[str, Any]) -> None:
        if publish_callback is not None:
            publish_callback(uid, event_payload)
        _emit_scan_event(redis_client, uid, event_payload)

    for loop in deadlines:
        uid = str(loop.user_id)
        dedup_key = proactive_dedup_key(uid, "deadline_48h", loop.id, window_bucket)
        if not _claim_scan_window(redis_client, dedup_key):
            deduplicated += 1
            continue
        _dispatch(
            uid,
            {
                "event": "proactive_trigger",
                "trigger_kind": "deadline_48h",
                "loop_id": str(loop.id),
                "title": loop.title[:200],
                "due_at": loop.due_at.isoformat() if loop.due_at else None,
                "dedup_key": dedup_key,
            },
        )
        deadlines_alerted += 1

    for goal in stalled_goals:
        uid = str(goal.user_id)
        dedup_key = proactive_dedup_key(uid, "stalled_goal_72h", goal.id, window_bucket)
        if not _claim_scan_window(redis_client, dedup_key):
            deduplicated += 1
            continue
        _dispatch(
            uid,
            {
                "event": "proactive_trigger",
                "trigger_kind": "stalled_goal_72h",
                "goal_id": str(goal.id),
                "title": goal.title[:200],
                "dedup_key": dedup_key,
            },
        )
        stalled_alerted += 1

    return {
        "deadlines_alerted": deadlines_alerted,
        "stalled_goals_alerted": stalled_alerted,
        "deduplicated": deduplicated,
    }


async def build_dashboard_briefing(
    db: AsyncSession,
    *,
    user_id: uuid.UUID,
    now: datetime | None = None,
) -> DashboardBriefingResponse:
    """Build a strictly user-scoped proactive briefing."""
    current_time = now or datetime.now(UTC)
    deadline_cutoff = current_time + timedelta(hours=48)
    stalled_cutoff = current_time - timedelta(hours=72)

    deadlines = list(
        (
            await db.execute(
                select(OpenLoop)
                .where(
                    OpenLoop.user_id == user_id,
                    OpenLoop.status.in_(["detected", "pending_approval", "scheduled"]),
                    OpenLoop.due_at.is_not(None),
                    OpenLoop.due_at >= current_time,
                    OpenLoop.due_at <= deadline_cutoff,
                )
                .order_by(OpenLoop.due_at.asc())
                .limit(20)
            )
        ).scalars().all()
    )

    stalled_goals = list(
        (
            await db.execute(
                select(Goal)
                .where(
                    Goal.user_id == user_id,
                    Goal.status == "active",
                    Goal.updated_at <= stalled_cutoff,
                )
                .order_by(Goal.updated_at.asc())
                .limit(20)
            )
        ).scalars().all()
    )

    recent_loops = list(
        (
            await db.execute(
                select(OpenLoop)
                .where(
                    OpenLoop.user_id == user_id,
                    OpenLoop.status.in_(["detected", "pending_approval", "scheduled"]),
                )
                .order_by(OpenLoop.created_at.desc())
                .limit(10)
            )
        ).scalars().all()
    )

    active_memories_count = int(
        await db.scalar(
            select(func.count(Memory.id)).where(
                Memory.user_id == user_id,
                Memory.superseded_by.is_(None),
                Memory.deleted_at.is_(None),
            )
        )
        or 0
    )
    active_goals_count = int(
        await db.scalar(
            select(func.count(Goal.id)).where(
                Goal.user_id == user_id,
                Goal.status == "active",
            )
        )
        or 0
    )
    open_loops_count = int(
        await db.scalar(
            select(func.count(OpenLoop.id)).where(
                OpenLoop.user_id == user_id,
                OpenLoop.status.in_(["detected", "pending_approval", "scheduled"]),
            )
        )
        or 0
    )

    return DashboardBriefingResponse(
        generated_at=current_time,
        upcoming_deadlines=[
            BriefingDeadlineItem(
                id=loop.id,
                title=loop.title,
                loop_type=loop.loop_type,
                status=loop.status,
                priority_score=loop.priority_score,
                due_at=loop.due_at,
                goal_id=loop.goal_id,
            )
            for loop in deadlines
        ],
        stalled_goals=[
            BriefingGoalItem(
                id=goal.id,
                title=goal.title,
                status=goal.status,
                progress_pct=goal.progress_pct,
                target_date=goal.target_date,
                updated_at=goal.updated_at,
            )
            for goal in stalled_goals
        ],
        recent_triggers=[
            BriefingDeadlineItem(
                id=loop.id,
                title=loop.title,
                loop_type=loop.loop_type,
                status=loop.status,
                priority_score=loop.priority_score,
                due_at=loop.due_at,
                goal_id=loop.goal_id,
            )
            for loop in recent_loops
        ],
        counts=BriefingCounts(
            active_memories=active_memories_count,
            active_goals=active_goals_count,
            open_loops=open_loops_count,
            upcoming_deadlines=len(deadlines),
            stalled_goals=len(stalled_goals),
        ),
    )
