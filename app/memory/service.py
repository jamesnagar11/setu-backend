from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import Message, Role
from app.chat.repositories.chats import owned
from app.core.exceptions import NotFoundError
from app.db.session import AsyncSessionLocal

from .context.budget import DEFAULT_BUDGET, DEFAULT_COUNTER, Budget, Counter
from .context.builder import Context, build
from .context.history import Exchange, load, prior
from .summaries.repository import latest
from .summaries.service import Preview, Summaries, Summarizer


@dataclass(frozen=True)
class Snapshot:
    question: str
    recent: list[Exchange]
    summary: str
    version: int | None
    after: int


class MemoryService:
    def __init__(
        self,
        sessions=AsyncSessionLocal,
        *,
        budget: Budget = DEFAULT_BUDGET,
        counter: Counter = DEFAULT_COUNTER,
        summarizer: Summarizer | None = None,
    ):
        self.sessions, self.budget, self.counter = sessions, budget, counter
        self.summaries = Summaries(sessions, budget, counter, summarizer or Preview())

    async def prepare(
        self,
        user_id: int,
        chat_id: UUID,
        *,
        system: str,
        question: str | None = None,
        current_turn_id: UUID | None = None,
        evidence: tuple[str, ...] = (),
    ) -> Context:
        snapshot = await self.snapshot(
            user_id, chat_id, question=question, current_turn_id=current_turn_id
        )
        return self.compose(snapshot, system=system, evidence=evidence)

    async def accepted_snapshot(
        self, db: AsyncSession, chat_id: UUID, before: int, question: str
    ) -> Snapshot:
        """Only called inside an already authorized, locked turn claim."""
        if before == 1:
            return Snapshot(question, [], "", None, 0)
        summary, recent = await prior(db, chat_id, before, self.budget.recent + 1)
        return Snapshot(
            question,
            recent,
            summary.content if summary else "",
            summary.version if summary else None,
            summary.through_seq if summary else 0,
        )

    async def snapshot(
        self,
        user_id: int,
        chat_id: UUID,
        *,
        question: str | None = None,
        current_turn_id: UUID | None = None,
    ) -> Snapshot:
        """Read once so retrieval and generation see the same history."""
        if (question is None) == (current_turn_id is None):
            raise ValueError("Provide exactly one question or turn ID")
        async with self.sessions() as db:
            chat = await owned(db, user_id, chat_id)
            before = chat.last_sequence + 1
            if current_turn_id is not None:
                msg = await db.scalar(
                    select(Message).where(
                        Message.chat_id == chat_id,
                        Message.turn_id == current_turn_id,
                        Message.role == Role.user,
                    )
                )
                if not msg:
                    raise NotFoundError("Turn not found")
                before, question = msg.sequence, msg.content
            summary = await latest(db, chat_id, before)
            after = summary.through_seq if summary else 0
            recent = await load(
                db, chat_id, after=after, before=before, limit=self.budget.recent + 1
            )
        return Snapshot(
            question or "",
            recent,
            summary.content if summary else "",
            summary.version if summary else None,
            after,
        )

    def compose(
        self, snapshot: Snapshot, *, system: str, evidence: tuple[str, ...] = ()
    ) -> Context:
        recent, after = snapshot.recent, snapshot.after
        result = build(
            system=system,
            question=snapshot.question,
            recent=recent[: self.budget.recent],
            summary=snapshot.summary,
            version=snapshot.version,
            evidence=evidence,
            budget=self.budget,
            counter=self.counter,
            after=after,
        )
        if len(recent) > self.budget.recent:
            result.omitted[f"turns:{after + 1}..{recent[-1].seq}"] = (
                "outside recent window"
            )
        return result
