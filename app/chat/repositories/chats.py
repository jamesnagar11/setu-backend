from datetime import datetime
from uuid import UUID

from sqlalchemy import select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppError, NotFoundError

from ..models import Chat
from ..schemas.chat import ChatPage, ChatView


async def owned(db: AsyncSession, user_id: int, chat_id: UUID, *, lock=False) -> Chat:
    stmt = select(Chat).where(Chat.id == chat_id, Chat.user_id == user_id)
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    chat = await db.scalar(stmt)
    if chat is None:
        raise NotFoundError("Chat not found.")
    return chat


async def page(
    db: AsyncSession, user_id: int, limit: int, cursor: str | None
) -> ChatPage:
    stmt = select(Chat).where(Chat.user_id == user_id)
    if cursor is not None:
        try:
            time, key = cursor.split("|")
            stamp = datetime.fromisoformat(time)
            if stamp.tzinfo is None:
                raise ValueError
            stmt = stmt.where(tuple_(Chat.updated_at, Chat.id) < (stamp, UUID(key)))
        except (ValueError, OverflowError) as exc:
            raise AppError("Invalid chat cursor.", code="INVALID_CURSOR") from exc
    rows = (
        await db.scalars(
            stmt.order_by(Chat.updated_at.desc(), Chat.id.desc()).limit(limit + 1)
        )
    ).all()
    result = ChatPage(items=[ChatView.model_validate(c) for c in rows[:limit]], next_cursor=None)
    if len(rows) > limit:
        last = result.items[-1]
        result.next_cursor = f"{last.updated_at.isoformat()}|{last.id}"
    return result
