from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import Chat, Message, Role

from .model import Summary


async def latest(
    db: AsyncSession, chat_id: UUID, before: int | None = None
) -> Summary | None:
    stmt = select(Summary).where(Summary.chat_id == chat_id)
    if before is not None:
        stmt = stmt.where(Summary.last_message_seq < before)
    return await db.scalar(stmt.order_by(Summary.version.desc()).limit(1))


async def pending(db: AsyncSession, recent: int, cursor: UUID | None):
    # Indexed probes. Processing a page at a time also bounds retries on bad chats.
    through = (
        select(Summary.through_seq)
        .where(Summary.chat_id == Chat.id)
        .order_by(Summary.version.desc())
        .limit(1)
        .correlate(Chat)
        .scalar_subquery()
    )
    extra = (
        select(Message.id)
        .where(
            Message.chat_id == Chat.id,
            Message.role == Role.user,
            Message.sequence > func.coalesce(through, 0),
        )
        .offset(recent)
        .limit(1)
        .exists()
    )
    stmt = select(Chat.user_id, Chat.id).where(extra)
    if cursor is not None:
        stmt = stmt.where(Chat.id > cursor)
    return (await db.execute(stmt.order_by(Chat.id).limit(8))).all()
