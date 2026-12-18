"""Load a bounded set of whole turns in user-request order."""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import Message, Role, ToolCall, Turn, TurnStatus


@dataclass(frozen=True)
class Exchange:
    seq: int
    question: str
    status: TurnStatus
    messages: tuple[dict, ...]
    sequences: tuple[int, ...]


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
        select(Message.turn_id, Message.sequence, Turn.status)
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
    groups: dict[UUID, list[Message]] = {turn: [] for turn, _, _ in starts}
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
    return [assemble(seq, status, groups[t], calls[t]) for t, seq, status in starts]
