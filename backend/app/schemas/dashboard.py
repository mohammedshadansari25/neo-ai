from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class BriefingDeadlineItem(BaseModel):
    id: uuid.UUID
    title: str
    loop_type: str
    status: str
    priority_score: float
    due_at: datetime | None = None
    goal_id: uuid.UUID | None = None


class BriefingGoalItem(BaseModel):
    id: uuid.UUID
    title: str
    status: str
    progress_pct: int
    target_date: datetime | None = None
    updated_at: datetime


class BriefingCounts(BaseModel):
    active_memories: int = Field(ge=0)
    active_goals: int = Field(ge=0)
    open_loops: int = Field(ge=0)
    upcoming_deadlines: int = Field(ge=0)
    stalled_goals: int = Field(ge=0)


class DashboardBriefingResponse(BaseModel):
    generated_at: datetime
    upcoming_deadlines: list[BriefingDeadlineItem] = Field(default_factory=list)
    stalled_goals: list[BriefingGoalItem] = Field(default_factory=list)
    recent_triggers: list[BriefingDeadlineItem] = Field(default_factory=list)
    counts: BriefingCounts
