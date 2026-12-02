import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentActionRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    action: Literal["create_goal", "update_goal", "create_open_loop", "update_open_loop"]
    title: str | None = Field(default=None, max_length=400)
    description: str | None = None
    target_id: uuid.UUID | None = None
    loop_type: Literal["deadline", "unfinished_task", "opportunity", "knowledge_gap"] | None = None
    status: str | None = None
    progress_pct: int | None = Field(default=None, ge=0, le=100)
    priority_score: float | None = Field(default=None, ge=0.0, le=1.0)
    due_at: datetime | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentStartRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    prompt: str = Field(min_length=1, max_length=10000)
    thread_id: str | None = Field(default=None, max_length=128)
    idempotency_key: str | None = Field(default=None, max_length=64)
    goal_id: uuid.UUID | None = None
    action: AgentActionRequest | None = None
    proposed_action: AgentActionRequest | None = None

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must not be empty or whitespace")
        return value


class AgentResumeRequest(BaseModel):
    approved: bool
    reason: str | None = Field(default=None, max_length=2000)


class AgentRunResponse(BaseModel):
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


class AgentRunResult(BaseModel):
    run: AgentRunResponse
    interrupted: bool
    pending_approval: dict[str, Any] | None = None
    state: dict[str, Any] | None = None
