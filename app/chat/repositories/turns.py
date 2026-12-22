from uuid import UUID, uuid4

from sqlalchemy import insert, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError

from ..models import Chat, InteractionSession, Message, Role, Turn, TurnStatus
from ..models.chat import now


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


async def claim_postgres(
    db: AsyncSession,
    user_id: int,
    chat_id: UUID,
    session_id: UUID,
    request_id: str,
    question: str,
) -> tuple[Turn, int] | None:
    """Lock the owned chat first and recheck the active session under lock.

    Both the sequence increase and message depend on the inserted turn. Missing
    sessions and replays affect no rows and go through the normal error checks.
    """
    at = now()
    owned = (
        select(Chat.id)
        .where(Chat.id == chat_id, Chat.user_id == user_id)
        .with_for_update()
        .cte("owned")
    )
    accepted = (
        pg_insert(Turn)
        .from_select(
            ["id", "chat_id", "session_id", "request_id", "status", "created_at"],
            select(
                literal(uuid4()),
                InteractionSession.chat_id,
                InteractionSession.id,
                literal(request_id),
                literal(TurnStatus.running.value),
                literal(at),
            )
            .join_from(
                owned, InteractionSession, InteractionSession.chat_id == owned.c.id
            )
            .where(
                InteractionSession.id == session_id,
                InteractionSession.ended_at.is_(None),
            )
            .with_for_update(of=InteractionSession),
            include_defaults=False,
        )
        .on_conflict_do_nothing(index_elements=[Turn.chat_id, Turn.request_id])
        .returning(*Turn.__table__.c)
        .cte("accepted")
    )
    sequence = (
        update(Chat)
        .where(Chat.id == accepted.c.chat_id)
        .values(last_sequence=Chat.last_sequence + 1, updated_at=at)
        .returning(Chat.last_sequence)
        .cte("allocated")
    )
    written = (
        insert(Message)
        .from_select(
            ["id", "chat_id", "turn_id", "sequence", "role", "content", "created_at"],
            select(
                literal(uuid4()),
                accepted.c.chat_id,
                accepted.c.id,
                select(sequence.c.last_sequence).scalar_subquery(),
                literal(Role.user.value),
                literal(question),
                literal(at),
            ),
            include_defaults=False,
        )
        .returning(Message.turn_id, Message.sequence)
        .cte("written")
    )
    stmt = select(Turn, written.c.sequence).from_statement(
        select(accepted, written.c.sequence).join(
            written, written.c.turn_id == accepted.c.id
        )
    )
    row = (await db.execute(stmt)).one_or_none()
    return (row[0], row[1]) if row else None
