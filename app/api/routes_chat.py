"""
POST /v1/chat/{session_id} — send a user message, get assistant reply.
"""
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.srop import pipeline

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    content: str = Field(min_length=1, max_length=10_000)


class ChatResponse(BaseModel):
    reply: str
    routed_to: str  # which sub-agent handled this turn
    trace_id: str


@router.post("/chat/{session_id}", response_model=ChatResponse)
async def chat(
    session_id: str,
    body: ChatRequest,
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """
    Run one turn of the SROP pipeline.

    Error cases:
    - Session not found → 404 (SessionNotFoundError from pipeline)
    - LLM timeout → 504 (UpstreamTimeoutError from pipeline)
    """
    result = await pipeline.run(session_id, body.content, db)
    return ChatResponse(
        reply=result.content,
        routed_to=result.routed_to,
        trace_id=result.trace_id,
    )