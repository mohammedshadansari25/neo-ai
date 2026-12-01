import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class GoalStatus(str, Enum):
    ACTIVE = "active"
    STALLED = "stalled"
    COMPLETED = "completed"
    ARCHIVED = "archived"


class OpenLoopType(str, Enum):
    DEADLINE = "deadline"
    UNFINISHED_TASK = "unfinished_task"
    OPPORTUNITY = "opportunity"
    KNOWLEDGE_GAP = "knowledge_gap"


class OpenLoopStatus(str, Enum):
    DETECTED = "detected"
    PENDING_APPROVAL = "pending_approval"
    SCHEDULED = "scheduled"
    COMPLETED = "completed"
    DISMISSED = "dismissed"


class GoalCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    description: str | None = None
    target_date: datetime | None = None
    status: GoalStatus = GoalStatus.ACTIVE
    progress_pct: int = Field(default=0, ge=0, le=100)


class GoalUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=300)
    description: str | None = None
    target_date: datetime | None = None
    status: GoalStatus | None = None
    progress_pct: int | None = Field(default=None, ge=0, le=100)


class GoalResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    title: str
    description: str | None = None
    target_date: datetime | None = None
    status: GoalStatus
    progress_pct: int
    created_at: datetime
    updated_at: datetime


class OpenLoopCreateRequest(BaseModel):
    goal_id: uuid.UUID | None = None
    source_item_id: uuid.UUID | None = None
    title: str = Field(min_length=1, max_length=400)
    description: str | None = None
    loop_type: OpenLoopType
    status: OpenLoopStatus = OpenLoopStatus.DETECTED
    priority_score: float = Field(default=0.5, ge=0.0, le=1.0)
    due_at: datetime | None = None
    completed_at: datetime | None = None
    proposed_tool_payload: dict[str, Any] | None = None


class OpenLoopUpdateRequest(BaseModel):
    goal_id: uuid.UUID | None = None
    source_item_id: uuid.UUID | None = None
    title: str | None = Field(default=None, min_length=1, max_length=400)
    description: str | None = None
    loop_type: OpenLoopType | None = None
    status: OpenLoopStatus | None = None
    priority_score: float | None = Field(default=None, ge=0.0, le=1.0)
    due_at: datetime | None = None
    completed_at: datetime | None = None
    proposed_tool_payload: dict[str, Any] | None = None


class OpenLoopResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    goal_id: uuid.UUID | None = None
    source_item_id: uuid.UUID | None = None
    title: str
    description: str | None = None
    loop_type: OpenLoopType
    status: OpenLoopStatus
    priority_score: float
    due_at: datetime | None = None
    completed_at: datetime | None = None
    proposed_tool_payload: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
