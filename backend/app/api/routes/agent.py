import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from sqlalchemy import select

from app.config import get_settings
from app.core.security import get_current_user
from app.db.models import AgentRun, AgentTrace, User
from app.db.session import AsyncSessionLocal
from app.schemas.agent import (
    AgentResumeRequest,
    AgentRunResponse,
    AgentRunResult,
    AgentStartRequest,
)
from app.services.agent_graph import (
    build_agent_graph,
    deterministic_idempotency_key,
)

router = APIRouter(prefix="/api/agent", tags=["agent"])


def _pg_connection_string() -> str:
    settings = get_settings()
    return settings.DATABASE_SYNC_URL.replace("postgresql+psycopg://", "postgresql://")


def _serialize_run(run: AgentRun) -> AgentRunResponse:
    return AgentRunResponse(
        id=run.id,
        thread_id=run.thread_id,
        workflow_name=run.workflow_name,
        goal_id=run.goal_id,
        status=run.status,
        state_version=run.state_version,
        current_node=run.current_node,
        pending_approval_payload=run.pending_approval_payload,
        error_message=run.error_message,
        created_at=run.created_at,
        updated_at=run.updated_at,
    )


async def _invoke_initial(run: AgentRun, prompt: str, action: dict | None) -> dict:
    async with AsyncPostgresSaver.from_conn_string(_pg_connection_string()) as checkpointer:
        await checkpointer.setup()
        graph = build_agent_graph(checkpointer)
        initial = {
            "state_version": 1,
            "user_id": str(run.user_id),
            "thread_id": run.thread_id,
            "prompt": prompt,
            "idempotency_key": run.pending_approval_payload["idempotency_key"] if run.pending_approval_payload else deterministic_idempotency_key(run.thread_id, action or {}),
            "proposed_action": action,
            "approved": None,
            "db_written": False,
        }
        return await graph.ainvoke(initial, config={"configurable": {"thread_id": run.thread_id}})


@router.post("/start", response_model=AgentRunResult, status_code=status.HTTP_201_CREATED)
@router.post("/run", response_model=AgentRunResult, status_code=status.HTTP_201_CREATED)
@router.post("", response_model=AgentRunResult, status_code=status.HTTP_201_CREATED)
async def start_agent(
    body: AgentStartRequest,
    current_user: User = Depends(get_current_user),
) -> AgentRunResult:
    action_model = body.action or body.proposed_action
    action = action_model.model_dump(exclude_none=True) if action_model is not None else None
    if action is not None and body.goal_id is not None:
        action["goal_id"] = str(body.goal_id)

    thread_id = body.thread_id or f"agent-{uuid.uuid4()}"
    action_key_payload = action or {}
    idempotency_key = body.idempotency_key or deterministic_idempotency_key(thread_id, action_key_payload)

    async with AsyncSessionLocal() as db:
        existing = (
            await db.execute(
                select(AgentRun).where(
                    AgentRun.thread_id == thread_id,
                    AgentRun.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            raise HTTPException(status_code=409, detail="Agent thread already exists")

        pending = None
        if action is not None:
            pending = {
                "action": "approve_mutation",
                "idempotency_key": idempotency_key,
                "payload": action,
            }
        run = AgentRun(
            user_id=current_user.id,
            thread_id=thread_id,
            workflow_name="day5_agent",
            goal_id=body.goal_id,
            status="running",
            state_version=1,
            current_node="memory_retrieval",
            pending_approval_payload=pending,
        )
        db.add(run)
        await db.flush()

        db.add(
            AgentTrace(
                user_id=current_user.id,
                thread_id=thread_id,
                workflow_name="day5_agent",
                step_name="start",
                idempotency_key=None,
                input_summary={"prompt": body.prompt},
                output_summary={"action": action},
                status="success",
            )
        )
        await db.commit()
        await db.refresh(run)

    state = await _invoke_initial(run, body.prompt, action)
    interrupted = "__interrupt__" in state

    async with AsyncSessionLocal() as db:
        run = (
            await db.execute(
                select(AgentRun).where(
                    AgentRun.thread_id == thread_id,
                    AgentRun.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Agent run not found")
        if interrupted:
            run.status = "interrupted"
            run.current_node = "human_gate"
            run.state_version = 3
            run.pending_approval_payload = pending
            interrupt_payload = state["__interrupt__"][0].value if isinstance(state.get("__interrupt__"), list) else pending
            if isinstance(interrupt_payload, dict):
                run.pending_approval_payload = interrupt_payload
            db.add(
                AgentTrace(
                    user_id=current_user.id,
                    thread_id=thread_id,
                    workflow_name="day5_agent",
                    step_name="human_gate",
                    idempotency_key=None,
                    input_summary={"prompt": body.prompt},
                    output_summary={"paused": True},
                    status="interrupted",
                )
            )
        else:
            run.status = "completed"
            run.current_node = "execute"
            run.pending_approval_payload = None
            run.state_version = int(state.get("state_version", 4))
        await db.commit()
        await db.refresh(run)

    return AgentRunResult(
        run=_serialize_run(run),
        interrupted=interrupted,
        pending_approval=run.pending_approval_payload,
        state=state,
    )


@router.get("/threads/{thread_id}", response_model=AgentRunResponse)
@router.get("/{thread_id}", response_model=AgentRunResponse)
async def inspect_agent(
    thread_id: str,
    current_user: User = Depends(get_current_user),
) -> AgentRunResponse:
    async with AsyncSessionLocal() as db:
        run = (
            await db.execute(
                select(AgentRun).where(
                    AgentRun.thread_id == thread_id,
                    AgentRun.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail="Agent thread not found")
    return _serialize_run(run)


@router.post("/threads/{thread_id}/resume", response_model=AgentRunResult)
@router.post("/{thread_id}/resume", response_model=AgentRunResult)
async def resume_agent(
    thread_id: str,
    body: AgentResumeRequest,
    current_user: User = Depends(get_current_user),
) -> AgentRunResult:
    async with AsyncSessionLocal() as db:
        run = (
            await db.execute(
                select(AgentRun)
                .where(
                    AgentRun.thread_id == thread_id,
                    AgentRun.user_id == current_user.id,
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Agent thread not found")
        if run.status != "interrupted":
            raise HTTPException(status_code=409, detail="Agent thread is not resumable")

        run.status = "resuming"
        run.current_node = "execute"
        run.updated_at = run.updated_at
        await db.commit()

    async with AsyncPostgresSaver.from_conn_string(_pg_connection_string()) as checkpointer:
        await checkpointer.setup()
        graph = build_agent_graph(checkpointer)
        state = await graph.ainvoke(
            Command(resume={"approved": body.approved, "reason": body.reason}),
            config={"configurable": {"thread_id": thread_id}},
        )

    async with AsyncSessionLocal() as db:
        run = (
            await db.execute(
                select(AgentRun).where(
                    AgentRun.thread_id == thread_id,
                    AgentRun.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=404, detail="Agent thread not found")
        if body.approved:
            run.status = "completed" if state.get("db_written") else "failed"
        else:
            run.status = "rejected"
        run.current_node = "execute"
        run.pending_approval_payload = None
        await db.commit()
        await db.refresh(run)

    return AgentRunResult(
        run=_serialize_run(run),
        interrupted=False,
        pending_approval=None,
        state=state,
    )
