"""
POST /v1/sessions — create a session.
"""
import uuid
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Session as DBSession, User
from app.db.session import get_db
from app.srop.state import SessionState

router = APIRouter(tags=["sessions"])

PlanTier = Literal["free", "pro", "enterprise"]


class CreateSessionRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    plan_tier: PlanTier = "free"


class CreateSessionResponse(BaseModel):
    session_id: str
    user_id: str


@router.post("/sessions", response_model=CreateSessionResponse)
async def create_session(
    body: CreateSessionRequest,
    db: AsyncSession = Depends(get_db),
) -> CreateSessionResponse:
    """
    Create a new session. Upsert the user if not seen before.

    On existing user: we keep their stored plan_tier rather than overwriting.
    Plan tier is a property of the user account, not something a session-create
    request should be able to change.
    """
    user = await db.get(User, body.user_id)
    if user is None:
        user = User(user_id=body.user_id, plan_tier=body.plan_tier)
        db.add(user)
        effective_tier: PlanTier = body.plan_tier
    else:
        effective_tier = user.plan_tier  # type: ignore[assignment]

    session_id = str(uuid.uuid4())
    initial_state = SessionState(user_id=body.user_id, plan_tier=effective_tier)
    db.add(
        DBSession(
            session_id=session_id,
            user_id=body.user_id,
            state=initial_state.to_db_dict(),
        )
    )

    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    return CreateSessionResponse(session_id=session_id, user_id=body.user_id)