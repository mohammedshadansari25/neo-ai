import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRunTraceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    thread_id: str
    workflow_name: str
    goal_id: uuid.UUID | None = None
    status: str
    state_version: int
    current_node: str | None = None
    pending_approval_payload: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class AgentTraceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    thread_id: str | None = None
    event_seq: int
    workflow_name: str
    step_name: str
    idempotency_key: str | None = None
    input_summary: dict[str, Any] | None = None
    output_summary: dict[str, Any] | None = None
    model_used: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    latency_ms: int | None = None
    status: str
    created_at: datetime


class TraceSummaryResponse(BaseModel):
    memories: int = Field(ge=0, description="Non-deleted memories, including superseded history.")
    active_goals: int = Field(ge=0, description="Goals with active status.")
    open_loops: int = Field(ge=0, description="Loops not completed or dismissed.")
    agent_runs: int = Field(ge=0, description="Agent runs owned by the authenticated user.")
