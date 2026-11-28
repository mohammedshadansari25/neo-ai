import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.db.models import CapturedItem, Goal, OpenLoop, User
from app.db.session import get_db
from app.schemas.goals import (
    GoalCreateRequest,
    GoalResponse,
    GoalStatus,
    GoalUpdateRequest,
    OpenLoopCreateRequest,
    OpenLoopResponse,
    OpenLoopStatus,
    OpenLoopUpdateRequest,
)

router = APIRouter(tags=["goals-and-loops"])


def _serialize_goal(goal: Goal) -> GoalResponse:
    return GoalResponse.model_validate(goal)


def _serialize_loop(loop: OpenLoop) -> OpenLoopResponse:
    return OpenLoopResponse.model_validate(loop)


@router.post("/api/goals", response_model=GoalResponse, status_code=status.HTTP_201_CREATED)
async def create_goal(
    body: GoalCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GoalResponse:
    goal = Goal(
        user_id=current_user.id,
        title=body.title,
        description=body.description,
        target_date=body.target_date,
        status=body.status.value,
        progress_pct=body.progress_pct,
    )
    db.add(goal)
    await db.commit()
    await db.refresh(goal)
    return _serialize_goal(goal)


@router.get("/api/goals", response_model=list[GoalResponse])
async def list_goals(
    status_filter: GoalStatus | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[GoalResponse]:
    query = select(Goal).where(Goal.user_id == current_user.id)
    if status_filter is not None:
        query = query.where(Goal.status == status_filter.value)
    query = query.order_by(Goal.created_at.desc())
    result = await db.execute(query)
    return [_serialize_goal(goal) for goal in result.scalars().all()]


@router.get("/api/goals/{goal_id}", response_model=GoalResponse)
async def get_goal(
    goal_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GoalResponse:
    result = await db.execute(
        select(Goal).where(
            Goal.id == goal_id,
            Goal.user_id == current_user.id,
        )
    )
    goal = result.scalar_one_or_none()
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    return _serialize_goal(goal)


@router.patch("/api/goals/{goal_id}", response_model=GoalResponse)
async def update_goal(
    goal_id: uuid.UUID,
    body: GoalUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GoalResponse:
    result = await db.execute(
        select(Goal)
        .where(
            Goal.id == goal_id,
            Goal.user_id == current_user.id,
        )
        .with_for_update()
    )
    goal = result.scalar_one_or_none()
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(goal, field, value.value if hasattr(value, "value") else value)
    await db.commit()
    await db.refresh(goal)
    return _serialize_goal(goal)


@router.delete("/api/goals/{goal_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_goal(
    goal_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(
        select(Goal).where(
            Goal.id == goal_id,
            Goal.user_id == current_user.id,
        ).with_for_update()
    )
    goal = result.scalar_one_or_none()
    if goal is None:
        raise HTTPException(status_code=404, detail="Goal not found")
    await db.delete(goal)
    await db.commit()


@router.post("/api/open-loops", response_model=OpenLoopResponse, status_code=status.HTTP_201_CREATED)
async def create_open_loop(
    body: OpenLoopCreateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OpenLoopResponse:
    if (
        body.completed_at is not None
        and body.status != OpenLoopStatus.COMPLETED
    ):
        raise HTTPException(
            status_code=422,
            detail="completed_at is only valid for completed open loops",
        )
    if body.goal_id is not None:
        goal = (
            await db.execute(
                select(Goal).where(
                    Goal.id == body.goal_id,
                    Goal.user_id == current_user.id,
                ).with_for_update()
            )
        ).scalar_one_or_none()
        if goal is None:
            raise HTTPException(status_code=404, detail="Goal not found")
    if body.source_item_id is not None:
        item = (
            await db.execute(
                select(CapturedItem).where(
                    CapturedItem.id == body.source_item_id,
                    CapturedItem.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if item is None:
            raise HTTPException(status_code=404, detail="Captured item not found")

    loop = OpenLoop(
        user_id=current_user.id,
        goal_id=body.goal_id,
        source_item_id=body.source_item_id,
        title=body.title,
        description=body.description,
        loop_type=body.loop_type.value,
        status=body.status.value,
        priority_score=body.priority_score,
        due_at=body.due_at,
        completed_at=(
            body.completed_at
            if body.completed_at is not None
            else datetime.now(UTC)
            if body.status == OpenLoopStatus.COMPLETED
            else None
        ),
        proposed_tool_payload=body.proposed_tool_payload,
    )
    db.add(loop)
    await db.commit()
    await db.refresh(loop)
    return _serialize_loop(loop)


@router.get("/api/open-loops", response_model=list[OpenLoopResponse])
async def list_open_loops(
    status_filter: OpenLoopStatus | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[OpenLoopResponse]:
    query = select(OpenLoop).where(OpenLoop.user_id == current_user.id)
    if status_filter is not None:
        query = query.where(OpenLoop.status == status_filter.value)
    query = query.order_by(OpenLoop.created_at.desc())
    result = await db.execute(query)
    return [_serialize_loop(loop) for loop in result.scalars().all()]


@router.get("/api/open-loops/{loop_id}", response_model=OpenLoopResponse)
async def get_open_loop(
    loop_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OpenLoopResponse:
    result = await db.execute(
        select(OpenLoop).where(
            OpenLoop.id == loop_id,
            OpenLoop.user_id == current_user.id,
        )
    )
    loop = result.scalar_one_or_none()
    if loop is None:
        raise HTTPException(status_code=404, detail="Open loop not found")
    return _serialize_loop(loop)


@router.patch("/api/open-loops/{loop_id}", response_model=OpenLoopResponse)
async def update_open_loop(
    loop_id: uuid.UUID,
    body: OpenLoopUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OpenLoopResponse:
    result = await db.execute(
        select(OpenLoop)
        .where(
            OpenLoop.id == loop_id,
            OpenLoop.user_id == current_user.id,
        )
        .with_for_update()
    )
    loop = result.scalar_one_or_none()
    if loop is None:
        raise HTTPException(status_code=404, detail="Open loop not found")

    updates = body.model_dump(exclude_unset=True)
    if "goal_id" in updates and updates["goal_id"] is not None:
        goal = (
            await db.execute(
                select(Goal).where(
                    Goal.id == updates["goal_id"],
                    Goal.user_id == current_user.id,
                ).with_for_update()
            )
        ).scalar_one_or_none()
        if goal is None:
            raise HTTPException(status_code=404, detail="Goal not found")
    if "source_item_id" in updates and updates["source_item_id"] is not None:
        item = (
            await db.execute(
                select(CapturedItem).where(
                    CapturedItem.id == updates["source_item_id"],
                    CapturedItem.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if item is None:
            raise HTTPException(status_code=404, detail="Captured item not found")

    next_status = updates.get("status")
    effective_status = (
        next_status
        if next_status is not None
        else OpenLoopStatus(loop.status)
    )
    requested_completed_at = updates.get("completed_at")
    if (
        requested_completed_at is not None
        and effective_status != OpenLoopStatus.COMPLETED
    ):
        raise HTTPException(
            status_code=422,
            detail="completed_at is only valid for completed open loops",
        )

    for field, value in updates.items():
        if field in {"status", "completed_at"}:
            continue
        setattr(loop, field, value.value if hasattr(value, "value") else value)
    if "status" in updates:
        loop.status = effective_status.value
        loop.completed_at = (
            requested_completed_at or datetime.now(UTC)
            if effective_status == OpenLoopStatus.COMPLETED
            else None
        )
    elif "completed_at" in updates:
        loop.completed_at = (
            requested_completed_at or datetime.now(UTC)
            if effective_status == OpenLoopStatus.COMPLETED
            else None
        )
    await db.commit()
    await db.refresh(loop)
    return _serialize_loop(loop)


@router.delete("/api/open-loops/{loop_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_open_loop(
    loop_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    result = await db.execute(
        select(OpenLoop).where(
            OpenLoop.id == loop_id,
            OpenLoop.user_id == current_user.id,
        ).with_for_update()
    )
    loop = result.scalar_one_or_none()
    if loop is None:
        raise HTTPException(status_code=404, detail="Open loop not found")
    await db.delete(loop)
    await db.commit()
