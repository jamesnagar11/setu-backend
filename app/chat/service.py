"""Short, durable writes. Use a separate AsyncSession per unit of work."""

from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import AppError, ConflictError

from .models import (
    Chat,
    Citation,
    InteractionSession,
    Message,
    Role,
    ToolCall,
    Turn,
    TurnStatus,
)
from .models.chat import now
from .repositories import chats, turns
from .schemas.message import Source


async def create(db: AsyncSession, user_id: int, title: str) -> Chat:
    chat = Chat(user_id=user_id, title=title)
    db.add(chat)
    await db.commit()
    return chat


@asynccontextmanager
async def write(db: AsyncSession, user_id: int, chat_id: UUID):
    # Auth may already have opened a transaction. Lock only this owner's
    # chat until commit so sequence assignment and request lookup are atomic.
    try:
        chat = await chats.owned(db, user_id, chat_id, lock=True)
        yield chat
        await db.commit()
    except BaseException:
        await db.rollback()
        raise


async def rename(db: AsyncSession, user_id: int, chat_id: UUID, title: str) -> Chat:
    async with write(db, user_id, chat_id) as chat:
        chat.title = title
        chat.updated_at = now()
    return chat


async def remove(db: AsyncSession, user_id: int, chat_id: UUID) -> None:
    async with write(db, user_id, chat_id) as chat:
        await db.delete(chat)


async def start_session(
    db: AsyncSession, user_id: int, chat_id: UUID
) -> InteractionSession:
    async with write(db, user_id, chat_id):
        session = InteractionSession(chat_id=chat_id)
        db.add(session)
    return session


async def end_session(
    db: AsyncSession, user_id: int, chat_id: UUID, session_id: UUID
) -> None:
    async with write(db, user_id, chat_id):
        session = await turns.session_for_chat(db, chat_id, session_id)
        if session.ended_at is None:
            session.ended_at = now()


def _append(
    db: AsyncSession, chat: Chat, turn: Turn, role: Role, content: str
) -> Message:
    chat.last_sequence += 1
    chat.updated_at = now()
    message = Message(
        id=uuid4(),
        chat_id=chat.id,
        turn_id=turn.id,
        sequence=chat.last_sequence,
        role=role,
        content=content,
    )
    db.add(message)
    return message


async def accept_turn(
    db: AsyncSession,
    user_id: int,
    chat_id: UUID,
    session_id: UUID,
    request_id: str,
    text: str,
    *,
    system_prompt: str | None = None,
) -> tuple[Turn, bool]:
    """Only a newly accepted turn should start generation."""
    if not text.strip() or not request_id.strip() or len(request_id) > 128:
        raise AppError("Invalid question or request ID.")
    async with write(db, user_id, chat_id) as chat:
        session = await turns.session_for_chat(db, chat_id, session_id)
        existing = await turns.find(db, chat_id, request_id)
        if existing:
            original = await db.scalar(
                select(Message.content).where(
                    Message.turn_id == existing.id, Message.role == Role.user
                )
            )
            if original != text:
                raise ConflictError("Request ID already used for another question.")
            return existing, False
        if session.ended_at:
            raise ConflictError("Session ended.")
        turn = Turn(session_id=session_id, chat_id=chat_id, request_id=request_id)
        db.add(turn)
        await db.flush()
        if system_prompt:
            _append(db, chat, turn, Role.system, system_prompt)
        _append(db, chat, turn, Role.user, text)
    return turn, True


async def start_turn(
    db: AsyncSession, user_id: int, chat_id: UUID, turn_id: UUID
) -> bool:
    async with write(db, user_id, chat_id):
        turn = await turns.get(db, chat_id, turn_id)
        if turn.status != TurnStatus.pending:
            return False
        turn.status = TurnStatus.running
    return True


async def record_tool(
    db: AsyncSession,
    user_id: int,
    chat_id: UUID,
    turn_id: UUID,
    *,
    call_id: str,
    name: str,
    arguments: dict,
    result: dict,
    failed: bool = False,
) -> ToolCall:
    """Record a finished request/result pair in one transaction."""
    if not all(v.strip() and len(v) <= 128 for v in (call_id, name)):
        raise AppError("Invalid tool identifier.")
    async with write(db, user_id, chat_id) as chat:
        turn = await turns.get(db, chat_id, turn_id)
        status = "failed" if failed else "completed"
        previous = await db.scalar(
            select(ToolCall).where(
                ToolCall.turn_id == turn_id, ToolCall.call_id == call_id
            )
        )
        if previous:
            if (
                previous.name,
                previous.arguments,
                previous.result,
                previous.status,
            ) != (name, arguments, result, status):
                raise ConflictError("Tool call ID already used.")
            return previous
        if turn.status != TurnStatus.running:
            raise ConflictError("Turn is not running.")
        request = _append(db, chat, turn, Role.assistant, "")
        reply = _append(db, chat, turn, Role.tool, "")
        await db.flush()
        call = ToolCall(
            turn_id=turn_id,
            call_id=call_id,
            name=name,
            arguments=arguments,
            result=result,
            status=status,
            request_message_id=request.id,
            result_message_id=reply.id,
        )
        db.add(call)
    return call


async def finish_turn(
    db: AsyncSession,
    user_id: int,
    chat_id: UUID,
    turn_id: UUID,
    status: TurnStatus,
    answer: str = "",
    sources: tuple[Source, ...] = (),
) -> bool:
    """First terminal transition wins, including concurrent stop and completion."""
    if status not in (TurnStatus.completed, TurnStatus.interrupted, TurnStatus.failed):
        raise AppError("Expected terminal status.")
    if not answer.strip() and (sources or status == TurnStatus.completed):
        raise AppError("Missing answer.")
    async with write(db, user_id, chat_id) as chat:
        turn = await turns.get(db, chat_id, turn_id)
        if turn.status not in (TurnStatus.pending, TurnStatus.running):
            return False
        if turn.status == TurnStatus.pending and status == TurnStatus.completed:
            raise ConflictError("Cannot complete a pending turn.")
        if answer.strip():
            message = _append(db, chat, turn, Role.assistant, answer)
            message.citations = [
                Citation(position=i, **source.model_dump(mode="json"))
                for i, source in enumerate(sources)
            ]
        turn.status = status
        turn.finished_at = now()
    return True
