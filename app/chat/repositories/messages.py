from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..models import Message, Role, Turn
from ..schemas.message import MessagePage, MessageView, Source
from .chats import owned


async def history(
    db: AsyncSession, user_id: int, chat_id: UUID, limit: int, cursor: int | None
) -> MessagePage:
    await owned(db, user_id, chat_id)
    # Assistant tool requests have no public content.
    stmt = (
        select(Message, Turn.status)
        .join(Turn, Message.turn_id == Turn.id)
        .where(
            Message.chat_id == chat_id,
            Message.role.in_([Role.user, Role.assistant]),
            Message.content != "",
        )
        .options(selectinload(Message.citations))
    )
    if cursor is not None:
        stmt = stmt.where(Message.sequence < cursor)
    rows = (
        await db.execute(stmt.order_by(Message.sequence.desc()).limit(limit + 1))
    ).all()
    items = [
        MessageView(
            id=m.id,
            turn_id=m.turn_id,
            sequence=m.sequence,
            role="user" if m.role == Role.user else "assistant",
            content=m.content,
            created_at=m.created_at,
            status=status,
            citations=[Source.model_validate(c) for c in m.citations],
        )
        for m, status in reversed(rows[:limit])
    ]
    return MessagePage(
        items=items, next_cursor=items[0].sequence if len(rows) > limit else None
    )
