import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from sqlalchemy import make_url, select

from app.config import get_settings
from app.db.models import AgentRun, AgentTrace, Goal, OpenLoop
from app.db.session import AsyncSessionLocal
from app.services.embedder import EmbeddingError, embed_text
from app.services.llm_gateway import estimate_cost_usd
from app.services.rag import (
    budget_memories_by_tokens,
    corrective_hybrid_search,
    hybrid_search,
)

_logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    state_version: int
    user_id: str
    thread_id: str
    prompt: str
    idempotency_key: str
    proposed_action: dict[str, Any] | None
    retrieved_memories: list[dict[str, Any]]
    plan: dict[str, Any]
    approved: bool | None
    rejection_reason: str | None
    db_written: bool
    written_id: str | None


def deterministic_idempotency_key(thread_id: str, action: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"thread_id": thread_id, "action": action},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


async def _trace(
    *,
    user_id: uuid.UUID,
    thread_id: str,
    step_name: str,
    status: Literal["success", "repaired", "interrupted", "failed", "skipped"],
    input_summary: dict[str, Any] | None = None,
    output_summary: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
    model_used: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    cost_usd: float | None = None,
    latency_ms: int | None = None,
) -> None:
    computed_cost = cost_usd
    if computed_cost is None and model_used is not None:
        computed_cost = estimate_cost_usd(model_used, tokens_in, tokens_out)
    async with AsyncSessionLocal() as db:
        db.add(
            AgentTrace(
                user_id=user_id,
                thread_id=thread_id,
                workflow_name="day5_agent",
                step_name=step_name,
                idempotency_key=idempotency_key,
                input_summary=input_summary,
                output_summary=output_summary,
                model_used=model_used,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=computed_cost,
                latency_ms=latency_ms,
                status=status,
            )
        )
        await db.commit()


async def node_memory_retrieval(state: AgentState) -> dict[str, Any]:
    user_id = uuid.UUID(state["user_id"])
    prompt = state["prompt"]
    settings = get_settings()

    async def _safe_embed(text_value: str) -> list[float]:
        return await embed_text(text_value)

    try:
        embedding = await embed_text(prompt)
    except EmbeddingError as exc:
        _logger.warning(
            "Agent query embedding unavailable; using full-text retrieval (%s)",
            type(exc).__name__,
        )
        embedding = None
    async with AsyncSessionLocal() as db:
        memories, crag_meta = await corrective_hybrid_search(
            db=db,
            user_id=user_id,
            query=prompt,
            query_embedding=embedding,
            limit=10,
            embed_fn=_safe_embed,
            search_fn=hybrid_search,
        )
    memories = budget_memories_by_tokens(
        memories, max_tokens=settings.CRAG_MAX_CONTEXT_TOKENS
    )
    retrieved = [
        {"id": str(memory.id), "content": memory.content, "memory_type": memory.memory_type}
        for memory in memories
    ]
    await _trace(
        user_id=user_id,
        thread_id=state["thread_id"],
        step_name="memory_retrieval",
        status="success",
        input_summary={"prompt": state["prompt"]},
        output_summary={"memory_count": len(retrieved), **crag_meta},
    )
    return {"retrieved_memories": retrieved, "state_version": 1, "db_written": False}


def _infer_action(prompt: str) -> dict[str, Any] | None:
    lowered = prompt.lower()
    if "goal" in lowered and ("create" in lowered or "add" in lowered):
        return {"action": "create_goal", "title": prompt[:300], "description": prompt}
    if "open loop" in lowered or "open_loop" in lowered:
        return {
            "action": "create_open_loop",
            "title": prompt[:400],
            "description": prompt,
            "loop_type": "unfinished_task",
        }
    return None


async def node_synthesis_planning(state: AgentState) -> dict[str, Any]:
    action = state.get("proposed_action") or _infer_action(state["prompt"])
    plan = {
        "summary": f"Plan for: {state['prompt']}",
        "memory_ids": [item["id"] for item in state.get("retrieved_memories", [])],
        "proposed_action": action,
    }
    await _trace(
        user_id=uuid.UUID(state["user_id"]),
        thread_id=state["thread_id"],
        step_name="synthesis_planning",
        status="success",
        input_summary={"prompt": state["prompt"]},
        output_summary=plan,
    )
    return {"proposed_action": action, "plan": plan, "state_version": 2}


async def node_human_gate(state: AgentState) -> dict[str, Any]:
    action = state.get("proposed_action")
    if action is None:
        return {"approved": True, "state_version": 3}

    decision = interrupt(
        {
            "action": "approve_mutation",
            "idempotency_key": state["idempotency_key"],
            "payload": action,
        }
    )
    approved = bool(decision.get("approved", False)) if isinstance(decision, dict) else False
    reason = decision.get("reason") if isinstance(decision, dict) else None
    return {
        "approved": approved,
        "rejection_reason": reason,
        "state_version": 3,
    }


async def node_execute(state: AgentState) -> dict[str, Any]:
    user_id = uuid.UUID(state["user_id"])
    action = state.get("proposed_action")
    if not state.get("approved") or action is None:
        async with AsyncSessionLocal() as db:
            run = (
                await db.execute(
                    select(AgentRun).where(
                        AgentRun.thread_id == state["thread_id"],
                        AgentRun.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            if run is not None:
                run.status = "rejected"
                run.current_node = "execute"
                run.pending_approval_payload = None
            db.add(
                AgentTrace(
                    user_id=user_id,
                    thread_id=state["thread_id"],
                    workflow_name="day5_agent",
                    step_name="execute",
                    idempotency_key=state["idempotency_key"],
                    input_summary={"approved": False},
                    output_summary={"written": False},
                    status="skipped",
                )
            )
            await db.commit()
        return {"db_written": False, "written_id": None, "state_version": 4}

    async with AsyncSessionLocal() as db:
        run = (
            await db.execute(
                select(AgentRun)
                .where(
                    AgentRun.thread_id == state["thread_id"],
                    AgentRun.user_id == user_id,
                )
                .with_for_update()
            )
        ).scalar_one_or_none()
        if run is None:
            raise RuntimeError("Agent run not found")

        existing_trace = (
            await db.execute(
                select(AgentTrace).where(
                    AgentTrace.user_id == user_id,
                    AgentTrace.idempotency_key == state["idempotency_key"],
                    AgentTrace.step_name == "execute",
                    AgentTrace.status == "success",
                )
            )
        ).scalar_one_or_none()

        written_id: uuid.UUID | None = None
        action_name = action["action"]
        if existing_trace is not None:
            output = existing_trace.output_summary or {}
            raw_id = output.get("written_id")
            written_id = uuid.UUID(str(raw_id)) if raw_id else None
        elif action_name == "create_goal":
            goal = Goal(
                user_id=user_id,
                title=action["title"],
                description=action.get("description"),
                status=action.get("status", "active"),
                progress_pct=action.get("progress_pct", 0),
            )
            db.add(goal)
            await db.flush()
            written_id = goal.id
        elif action_name == "update_goal":
            goal = (
                await db.execute(
                    select(Goal)
                    .where(
                        Goal.id == action["target_id"],
                        Goal.user_id == user_id,
                    )
                    .with_for_update()
                )
            ).scalar_one_or_none()
            if goal is None:
                raise RuntimeError("Goal not found")
            if action.get("title") is not None:
                goal.title = action["title"]
            if action.get("description") is not None:
                goal.description = action["description"]
            if action.get("status") is not None:
                goal.status = action["status"]
            if action.get("progress_pct") is not None:
                goal.progress_pct = action["progress_pct"]
            written_id = goal.id
        elif action_name == "create_open_loop":
            goal_id = action.get("goal_id")
            goal_uuid: uuid.UUID | None = None
            if goal_id is not None:
                try:
                    goal_uuid = uuid.UUID(str(goal_id))
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Goal not found") from exc
                owned_goal = await db.scalar(
                    select(Goal.id).where(
                        Goal.id == goal_uuid,
                        Goal.user_id == user_id,
                    )
                )
                if owned_goal is None:
                    raise RuntimeError("Goal not found")
            loop = OpenLoop(
                user_id=user_id,
                goal_id=goal_uuid if goal_id is not None else None,
                title=action["title"],
                description=action.get("description"),
                loop_type=action.get("loop_type", "unfinished_task"),
                status=action.get("status", "pending_approval"),
                priority_score=action.get("priority_score", 0.5),
                due_at=action.get("due_at"),
                proposed_tool_payload=action,
            )
            db.add(loop)
            await db.flush()
            written_id = loop.id
        elif action_name == "update_open_loop":
            loop = (
                await db.execute(
                    select(OpenLoop)
                    .where(
                        OpenLoop.id == action["target_id"],
                        OpenLoop.user_id == user_id,
                    )
                    .with_for_update()
                )
            ).scalar_one_or_none()
            if loop is None:
                raise RuntimeError("Open loop not found")
            if action.get("title") is not None:
                loop.title = action["title"]
            if action.get("description") is not None:
                loop.description = action["description"]
            if action.get("status") is not None:
                loop.status = action["status"]
            if action.get("priority_score") is not None:
                loop.priority_score = action["priority_score"]
            if action.get("due_at") is not None:
                loop.due_at = action["due_at"]
            written_id = loop.id
        else:
            raise RuntimeError("Unsupported mutating action")

        await db.flush()

        postcondition = False
        if action_name in {"create_goal", "update_goal"}:
            verified = (
                await db.execute(
                    select(Goal).where(
                        Goal.id == written_id,
                        Goal.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            postcondition = verified is not None
        else:
            verified_loop = (
                await db.execute(
                    select(OpenLoop).where(
                        OpenLoop.id == written_id,
                        OpenLoop.user_id == user_id,
                    )
                )
            ).scalar_one_or_none()
            postcondition = verified_loop is not None

        if not postcondition:
            run.status = "failed"
            run.error_message = "Postcondition DB verification failed"
            db.add(
                AgentTrace(
                    user_id=user_id,
                    thread_id=state["thread_id"],
                    workflow_name="day5_agent",
                    step_name="execute",
                    idempotency_key=state["idempotency_key"],
                    input_summary={"action": action_name},
                    output_summary={"written": False, "postcondition": False},
                    status="failed",
                )
            )
            await db.commit()
            return {"db_written": False, "written_id": None, "state_version": 4}

        run.status = "completed"
        run.current_node = "execute"
        run.pending_approval_payload = None
        run.error_message = None
        db.add(
            AgentTrace(
                user_id=user_id,
                thread_id=state["thread_id"],
                workflow_name="day5_agent",
                step_name="execute",
                idempotency_key=state["idempotency_key"],
                input_summary={"action": action_name, "approved": True},
                output_summary={"written": True, "written_id": str(written_id), "postcondition": True},
                status="success",
            )
        )
        await db.commit()
        return {"db_written": True, "written_id": str(written_id), "state_version": 4}


def build_agent_graph(checkpointer: AsyncPostgresSaver):
    builder = StateGraph(AgentState)
    builder.add_node("memory_retrieval", node_memory_retrieval)
    builder.add_node("synthesis_planning", node_synthesis_planning)
    builder.add_node("human_gate", node_human_gate)
    builder.add_node("execute", node_execute)
    builder.add_edge(START, "memory_retrieval")
    builder.add_edge("memory_retrieval", "synthesis_planning")
    builder.add_edge("synthesis_planning", "human_gate")
    builder.add_edge("human_gate", "execute")
    builder.add_edge("execute", END)
    return builder.compile(checkpointer=checkpointer)


def _postgres_connection_string() -> str:
    settings = get_settings()
    url = make_url(settings.DATABASE_SYNC_URL)
    if url.drivername not in {
        "postgresql",
        "postgresql+asyncpg",
        "postgresql+psycopg",
    }:
        raise ValueError("Agent checkpointer requires a PostgreSQL connection URL")
    if not url.username or not url.host or not url.database:
        raise ValueError(
            "Agent checkpointer URL must specify a username, host, and database"
        )
    return url.set(drivername="postgresql").render_as_string(hide_password=False)


@asynccontextmanager
async def open_agent_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    async with AsyncPostgresSaver.from_conn_string(
        _postgres_connection_string()
    ) as checkpointer:
        yield checkpointer


async def ensure_checkpointer_setup() -> None:
    async with AsyncPostgresSaver.from_conn_string(
        _postgres_connection_string()
    ) as checkpointer:
        await checkpointer.setup()


async def reap_stale_agent_runs(
    db: Any,
    *,
    timeout_seconds: int | None = None,
    user_id: uuid.UUID | None = None,
) -> int:
    """Mark stalled 'running'/'resuming' AgentRun rows past timeout as 'failed'."""
    settings = get_settings()
    timeout = (
        settings.STALE_AGENT_RUN_TIMEOUT_SECONDS
        if timeout_seconds is None
        else max(1, timeout_seconds)
    )
    cutoff = datetime.now(UTC) - timedelta(seconds=timeout)
    stmt = select(AgentRun).where(
        AgentRun.status.in_(["running", "resuming"]),
        AgentRun.updated_at < cutoff,
    )
    if user_id is not None:
        stmt = stmt.where(AgentRun.user_id == user_id)
    stmt = stmt.with_for_update(skip_locked=True)

    stale_runs = list((await db.execute(stmt)).scalars().all())
    for run in stale_runs:
        run.status = "failed"
        run.error_message = f"Stale run reaped after {timeout}s timeout"
        db.add(
            AgentTrace(
                user_id=run.user_id,
                thread_id=run.thread_id,
                workflow_name=run.workflow_name,
                step_name="stale_run_reaper",
                input_summary={"timeout_seconds": timeout},
                output_summary={"reaped": True},
                status="failed",
            )
        )
    if stale_runs:
        await db.commit()
    return len(stale_runs)


async def run_agent_thread(initial_state: dict[str, Any], thread_id: str):
    async with open_agent_checkpointer() as checkpointer:
        graph = build_agent_graph(checkpointer)
        return await graph.ainvoke(initial_state, config={"configurable": {"thread_id": thread_id}})


async def resume_agent_thread(thread_id: str, approved: bool, reason: str | None = None):
    async with open_agent_checkpointer() as checkpointer:
        graph = build_agent_graph(checkpointer)
        return await graph.ainvoke(
            Command(resume={"approved": approved, "reason": reason}),
            config={"configurable": {"thread_id": thread_id}},
        )
