import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Cookie, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    get_current_user,
    hash_password,
    hash_refresh_token,
    verify_password,
)
from app.db.models import (
    AgentRun,
    CapturedItem,
    Goal,
    Memory,
    OpenLoop,
    RefreshToken,
    User,
)
from app.db.session import get_db
from app.schemas.auth import (
    AuthRequest,
    LogoutResponse,
    TokenResponse,
    UserProfileResponse,
)

router = APIRouter(tags=["auth"])
REFRESH_COOKIE_NAME = "neo_refresh"


class UserSummaryResponse(BaseModel):
    id: uuid.UUID
    email: str
    created_at: datetime
    active_memories: int
    captured_items: int
    open_loops: int
    active_goals: int
    agent_runs: int


class ExportProfile(BaseModel):
    id: uuid.UUID
    email: str
    created_at: datetime


class ExportMemory(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    memory_type: str
    content: str
    valid_from: datetime
    confidence: float
    metadata_json: dict[str, object]
    created_at: datetime


class ExportGoal(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    description: str | None
    target_date: datetime | None
    status: str
    progress_pct: int
    created_at: datetime
    updated_at: datetime


class ExportOpenLoop(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    goal_id: uuid.UUID | None
    source_item_id: uuid.UUID | None
    title: str
    description: str | None
    loop_type: str
    status: str
    priority_score: float
    due_at: datetime | None
    completed_at: datetime | None
    proposed_tool_payload: dict[str, object] | None
    created_at: datetime
    updated_at: datetime


class UserExportResponse(BaseModel):
    profile: ExportProfile
    exported_at: datetime
    memories: list[ExportMemory]
    goals: list[ExportGoal]
    open_loops: list[ExportOpenLoop]


def _set_refresh_cookie(response: Response, raw_token: str) -> None:
    settings = get_settings()
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=False,
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        path="/api/auth",
    )


async def _issue_tokens(db: AsyncSession, response: Response, user: User) -> TokenResponse:
    settings = get_settings()
    raw_refresh, refresh_hash = generate_refresh_token()
    expires_at = datetime.now(UTC) + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)

    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=refresh_hash,
            expires_at=expires_at,
        )
    )
    await db.commit()

    _set_refresh_cookie(response, raw_refresh)
    return TokenResponse(
        access_token=create_access_token(user.id),
        user=UserProfileResponse(
            id=user.id,
            email=user.email,
            profile_summary=user.profile_summary,
        ),
    )


@router.post("/api/auth/register", response_model=TokenResponse, status_code=201)
async def register(
    body: AuthRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    existing = (
        await db.execute(select(User).where(func.lower(User.email) == body.email))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Email already registered")

    user = User(
        email=body.email,
        hashed_password=hash_password(body.password),
        profile_summary={},
    )
    db.add(user)
    await db.flush()
    return await _issue_tokens(db, response, user)


@router.post("/api/auth/login", response_model=TokenResponse)
async def login(
    body: AuthRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    user = (
        await db.execute(select(User).where(func.lower(User.email) == body.email))
    ).scalar_one_or_none()
    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    return await _issue_tokens(db, response, user)


@router.post("/api/auth/refresh", response_model=TokenResponse)
async def refresh(
    response: Response,
    neo_refresh: str | None = Cookie(default=None),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    if not neo_refresh:
        raise HTTPException(status_code=401, detail="Missing refresh token")

    token_hash = hash_refresh_token(neo_refresh)
    now = datetime.now(UTC)
    token_row = (
        await db.execute(
            select(RefreshToken).where(
                RefreshToken.token_hash == token_hash,
                RefreshToken.revoked_at.is_(None),
                RefreshToken.expires_at > now,
            )
        )
    ).scalar_one_or_none()
    if token_row is None:
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")

    user = (await db.execute(select(User).where(User.id == token_row.user_id))).scalar_one_or_none()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")

    # Rotate refresh token atomically
    token_row.revoked_at = now
    return await _issue_tokens(db, response, user)


@router.post("/api/auth/logout", response_model=LogoutResponse)
async def logout(
    response: Response,
    neo_refresh: str | None = Cookie(default=None),
    db: AsyncSession = Depends(get_db),
) -> LogoutResponse:
    if neo_refresh:
        token_hash = hash_refresh_token(neo_refresh)
        token_row = (
            await db.execute(
                select(RefreshToken).where(
                    RefreshToken.token_hash == token_hash,
                    RefreshToken.revoked_at.is_(None),
                )
            )
        ).scalar_one_or_none()
        if token_row is not None:
            token_row.revoked_at = datetime.now(UTC)
            await db.commit()

    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/api/auth")
    return LogoutResponse(ok=True)


@router.get("/api/me", response_model=UserProfileResponse)
async def me(current_user: User = Depends(get_current_user)) -> UserProfileResponse:
    return UserProfileResponse(
        id=current_user.id,
        email=current_user.email,
        profile_summary=current_user.profile_summary,
    )


@router.get("/api/auth/me/summary", response_model=UserSummaryResponse)
async def me_summary(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserSummaryResponse:
    active_memories = await db.scalar(
        select(func.count(Memory.id)).where(
            Memory.user_id == current_user.id,
            Memory.superseded_by.is_(None),
            Memory.deleted_at.is_(None),
        )
    )
    captured_items = await db.scalar(
        select(func.count(CapturedItem.id)).where(
            CapturedItem.user_id == current_user.id
        )
    )
    open_loops = await db.scalar(
        select(func.count(OpenLoop.id)).where(OpenLoop.user_id == current_user.id)
    )
    active_goals = await db.scalar(
        select(func.count(Goal.id)).where(
            Goal.user_id == current_user.id,
            Goal.status == "active",
        )
    )
    agent_runs = await db.scalar(
        select(func.count(AgentRun.id)).where(AgentRun.user_id == current_user.id)
    )
    return UserSummaryResponse(
        id=current_user.id,
        email=current_user.email,
        created_at=current_user.created_at,
        active_memories=int(active_memories or 0),
        captured_items=int(captured_items or 0),
        open_loops=int(open_loops or 0),
        active_goals=int(active_goals or 0),
        agent_runs=int(agent_runs or 0),
    )


@router.get("/api/auth/me/export", response_model=UserExportResponse)
async def me_export(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> UserExportResponse:
    memories = (
        await db.execute(
            select(Memory)
            .where(
                Memory.user_id == current_user.id,
                Memory.superseded_by.is_(None),
                Memory.deleted_at.is_(None),
            )
            .order_by(Memory.created_at)
        )
    ).scalars().all()
    goals = (
        await db.execute(
            select(Goal)
            .where(Goal.user_id == current_user.id)
            .order_by(Goal.created_at, Goal.title)
        )
    ).scalars().all()
    open_loops = (
        await db.execute(
            select(OpenLoop)
            .where(OpenLoop.user_id == current_user.id)
            .order_by(OpenLoop.created_at)
        )
    ).scalars().all()

    return UserExportResponse(
        profile=ExportProfile(
            id=current_user.id,
            email=current_user.email,
            created_at=current_user.created_at,
        ),
        exported_at=datetime.now(UTC),
        memories=[ExportMemory.model_validate(memory) for memory in memories],
        goals=[ExportGoal.model_validate(goal) for goal in goals],
        open_loops=[ExportOpenLoop.model_validate(loop) for loop in open_loops],
    )
