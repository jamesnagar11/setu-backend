from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError

from ..models import InteractionSession, Turn


async def session_for_chat(
    db: AsyncSession, chat_id: UUID, session_id: UUID
) -> InteractionSession:
    session = await db.scalar(
        select(InteractionSession).where(
            InteractionSession.chat_id == chat_id, InteractionSession.id == session_id
        )
    )
    if not session:
        raise NotFoundError("Session not found.")
    return session


async def find(db: AsyncSession, chat_id: UUID, request_id: str) -> Turn | None:
    return await db.scalar(
        select(Turn)
        .where(Turn.chat_id == chat_id, Turn.request_id == request_id)
        .execution_options(populate_existing=True)
    )


async def get(db: AsyncSession, chat_id: UUID, turn_id: UUID) -> Turn:
    turn = await db.scalar(
        select(Turn)
        .where(Turn.chat_id == chat_id, Turn.id == turn_id)
        .execution_options(populate_existing=True)
    )
    if turn is None:
        raise NotFoundError("Turn not found.")
    return turn
