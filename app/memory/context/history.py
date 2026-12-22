"""Load a bounded set of whole turns in user-request order."""

from dataclasses import dataclass, replace
from uuid import UUID

from sqlalchemy import func, literal, select, true
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.chat.models import Message, Role, ToolCall, Turn, TurnStatus

from ..summaries.model import Summary


@dataclass(frozen=True)
class Exchange:
    seq: int
    question: str
    status: TurnStatus
    messages: tuple[dict, ...]
    sequences: tuple[int, ...]
    workflow_context: dict | None = None


def assemble(
    seq: int, status: TurnStatus, rows: list[Message], calls: list[ToolCall]
) -> Exchange:
    user = next(m for m in rows if m.sequence == seq)
    public = [m for m in rows if m.role != Role.system]
    messages: list[dict] = []
    if status == TurnStatus.interrupted:
        # Preserve the request, never present the partial text as a settled answer.
        messages = [
            {"role": "user", "content": user.content},
            {"role": "assistant", "content": "[Response interrupted]"},
        ]
    elif status == TurnStatus.completed:
        requests = {c.request_message_id: c for c in calls}
        results = {c.result_message_id: c for c in calls}
        ids = {m.id for m in public}
        if (
            (requests.keys() | results.keys()) <= ids
            and public[-1].role == Role.assistant
            and public[-1].content
        ):
            for m in public:
                if m.id in requests:
                    call = requests[m.id]
                    messages.append(
                        {
                            "role": "assistant",
                            "tool_call": {
                                "id": call.call_id,
                                "name": call.name,
                                "arguments": call.arguments,
                            },
                        }
                    )
                elif m.id in results:
                    call = results[m.id]
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "status": call.status,
                            "result": call.result,
                        }
                    )
                elif m.role == Role.tool or not m.content:
                    messages = []
                    break
                else:
                    messages.append({"role": m.role.value, "content": m.content})
    return Exchange(
        seq, user.content, status, tuple(messages), tuple(m.sequence for m in public)
    )


async def load(
    db: AsyncSession,
    chat_id: UUID,
    *,
    after: int,
    before: int,
    limit: int,
    oldest: bool = False,
) -> list[Exchange]:
    """Caller checks ownership. Two bounded queries plus one for structured tools."""
    stmt = (
        select(Message.turn_id, Message.sequence, Turn.status, Turn.workflow_context)
        .join(Turn, Turn.id == Message.turn_id)
        .where(
            Message.chat_id == chat_id,
            Message.role == Role.user,
            Message.sequence > after,
            Message.sequence < before,
        )
    )
    if not oldest:
        stmt = stmt.where(
            Turn.status.in_(
                [TurnStatus.completed, TurnStatus.interrupted, TurnStatus.failed]
            )
        )
    starts = (
        await db.execute(
            stmt.order_by(
                Message.sequence if oldest else Message.sequence.desc()
            ).limit(limit)
        )
    ).all()
    if not starts:
        return []
    groups: dict[UUID, list[Message]] = {turn: [] for turn, _, _, _ in starts}
    calls: dict[UUID, list[ToolCall]] = {turn: [] for turn in groups}
    for m in await db.scalars(
        select(Message)
        .where(
            Message.chat_id == chat_id,
            Message.turn_id.in_(groups.keys()),
            Message.sequence < before,
        )
        .order_by(Message.sequence)
    ):
        groups[m.turn_id].append(m)
    if any(m.role == Role.tool for rows in groups.values() for m in rows):
        for call in await db.scalars(
            select(ToolCall).where(ToolCall.turn_id.in_(groups.keys()))
        ):
            calls[call.turn_id].append(call)
    return [
        replace(assemble(seq, status, groups[t], calls[t]), workflow_context=ctx)
        for t, seq, status, ctx in starts
    ]


async def prior(
    db: AsyncSession, chat_id: UUID, before: int, limit: int
) -> tuple[Summary | None, list[Exchange]]:
    """Read a single consistent snapshot, including empty and summarized chats.

    Limit user turns before joining any messages. A tool request joins at most
    one call, so neither long chats nor tool pairs cause a per-turn query.
    """
    latest = (
        select(Summary)
        .where(Summary.chat_id == chat_id, Summary.last_message_seq < before)
        .order_by(Summary.version.desc())
        .limit(1)
        .cte("latest")
    )
    summary = aliased(Summary, latest)
    boundary = func.coalesce(select(latest.c.through_seq).scalar_subquery(), 0)
    starts = (
        select(Message.turn_id, Message.sequence, Turn.status, Turn.workflow_context)
        .join(Turn, Turn.id == Message.turn_id)
        .where(
            Message.chat_id == chat_id,
            Message.role == Role.user,
            Message.sequence > boundary,
            Message.sequence < before,
            Turn.status.in_(
                [TurnStatus.completed, TurnStatus.interrupted, TurnStatus.failed]
            ),
        )
        .order_by(Message.sequence.desc())
        .limit(limit)
        .subquery()
    )
    stmt = (
        select(
            summary,
            starts.c.sequence,
            starts.c.status,
            starts.c.workflow_context,
            Message,
            ToolCall,
        )
        .select_from(select(literal(1)).subquery())
        .outerjoin(latest, true())
        .outerjoin(starts, true())
        .outerjoin(
            Message,
            (Message.turn_id == starts.c.turn_id)
            & (Message.chat_id == chat_id)
            & (Message.sequence < before),
        )
        .outerjoin(
            ToolCall,
            (ToolCall.request_message_id == Message.id)
            & (ToolCall.turn_id == Message.turn_id),
        )
        .order_by(starts.c.sequence.desc(), Message.sequence)
    )
    groups: dict[
        int, tuple[TurnStatus, dict | None, list[Message], list[ToolCall]]
    ] = {}
    current = None
    for current, seq, status, context, msg, call in await db.execute(stmt):
        if msg is None:
            continue
        _, _, messages, calls = groups.setdefault(seq, (status, context, [], []))
        messages.append(msg)
        if call is not None:
            calls.append(call)
    return current, [
        replace(assemble(seq, status, messages, calls), workflow_context=ctx)
        for seq, (status, ctx, messages, calls) in groups.items()
    ]
