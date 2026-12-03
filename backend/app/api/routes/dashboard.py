from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import get_current_user
from app.db.models import User
from app.db.session import get_db
from app.schemas.dashboard import DashboardBriefingResponse
from app.services.proactive import build_dashboard_briefing

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/briefing", response_model=DashboardBriefingResponse)
async def get_dashboard_briefing(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DashboardBriefingResponse:
    return await build_dashboard_briefing(db, user_id=current_user.id)
