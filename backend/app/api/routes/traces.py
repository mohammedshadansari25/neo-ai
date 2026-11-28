from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select

from app.core.security import get_current_user
from app.db.models import AgentRun, AgentTrace, Goal, Memory, OpenLoop, User
from app.db.session import AsyncSessionLocal
from app.schemas.traces import (
    AgentRunTraceResponse,
    AgentTraceResponse,
    TraceSummaryResponse,
)

router = APIRouter(prefix="/api/traces", tags=["traces"])


@router.get("/runs", response_model=list[AgentRunTraceResponse])
async def list_agent_runs(
    current_user: User = Depends(get_current_user),
    limit: int = Query(default=50, ge=1, le=100),
) -> list[AgentRunTraceResponse]:
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            select(AgentRun)
            .where(AgentRun.user_id == current_user.id)
            .order_by(AgentRun.created_at.desc(), AgentRun.id.desc())
            .limit(limit)
        )
        return [
            AgentRunTraceResponse.model_validate(run)
            for run in result.scalars().all()
        ]


@router.get("/threads/{thread_id}", response_model=list[AgentTraceResponse])
async def list_thread_traces(
    thread_id: str,
    current_user: User = Depends(get_current_user),
) -> list[AgentTraceResponse]:
    async with AsyncSessionLocal() as db:
        run = await db.scalar(
            select(AgentRun.id).where(
                AgentRun.thread_id == thread_id,
                AgentRun.user_id == current_user.id,
            )
        )
        if run is None:
            raise HTTPException(status_code=404, detail="Agent thread not found")

        result = await db.execute(
            select(AgentTrace)
            .where(
                AgentTrace.thread_id == thread_id,
                AgentTrace.user_id == current_user.id,
            )
            .order_by(AgentTrace.event_seq.asc())
        )
        return [
            AgentTraceResponse.model_validate(trace)
            for trace in result.scalars().all()
        ]


@router.get("/summary", response_model=TraceSummaryResponse)
async def get_trace_summary(
    current_user: User = Depends(get_current_user),
) -> TraceSummaryResponse:
    async with AsyncSessionLocal() as db:
        memories = await db.scalar(
            select(func.count(Memory.id)).where(
                Memory.user_id == current_user.id,
                Memory.deleted_at.is_(None),
            )
        )
        active_goals = await db.scalar(
            select(func.count(Goal.id)).where(
                Goal.user_id == current_user.id,
                Goal.status == "active",
            )
        )
        open_loops = await db.scalar(
            select(func.count(OpenLoop.id)).where(
                OpenLoop.user_id == current_user.id,
                OpenLoop.status.notin_(("completed", "dismissed")),
            )
        )
        agent_runs = await db.scalar(
            select(func.count(AgentRun.id)).where(AgentRun.user_id == current_user.id)
        )

    return TraceSummaryResponse(
        memories=memories or 0,
        active_goals=active_goals or 0,
        open_loops=open_loops or 0,
        agent_runs=agent_runs or 0,
    )
