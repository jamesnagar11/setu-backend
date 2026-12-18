import asyncio
import logging
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.models import TurnStatus
from app.chat.repositories.chats import owned

from ..context.budget import Budget, Counter, encode
from ..context.history import Exchange, load
from .model import Summary
from .repository import latest, pending

log = logging.getLogger(__name__)
BATCH = 8


def fits(value: str, counter: Counter, limit: int) -> bool:
    return (
        counter.count(
            [{"role": "user", "content": encode({"conversation_summary": value})}]
        )
        <= limit
    )


class Summarizer(Protocol):
    name: str

    async def summarize(
        self, previous: str, turns: list[Exchange], counter: Counter, limit: int
    ) -> str: ...


class Preview:
    """Deterministic test double. Keep short excerpts, never raw tools."""

    name = "preview-v1"

    async def summarize(
        self, previous: str, turns: list[Exchange], counter: Counter, limit: int
    ) -> str:
        lines = [
            f"{t.question[:64]} / {t.messages[-1]['content'][:80]}"
            for t in reversed(turns)
            if t.messages
        ]
        text = "\n".join(lines + ([previous] if previous else []))
        while text and not fits(text, counter, limit):
            text = text[: len(text) * 9 // 10]
        return text


class Summaries:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        budget: Budget,
        counter: Counter,
        model: Summarizer,
    ):
        self.sessions, self.budget, self.counter, self.model = (
            sessions,
            budget,
            counter,
            model,
        )

    async def advance(
        self, user_id: int, chat_id: UUID, *, regenerate: bool = False
    ) -> bool:
        async with self.sessions() as db:
            chat = await owned(db, user_id, chat_id)
            prev = await latest(db, chat_id)
            before = chat.last_sequence + 1
        if regenerate and not prev:
            return False
        original = prev.version if prev else 0
        base = None if regenerate else prev
        after = base.through_seq if base else 0
        high = base.last_message_seq if base else 0
        first = base.from_seq if base else 0
        text = base.content if base else ""
        target = prev.through_seq if regenerate and prev else None
        while True:
            async with self.sessions() as db:
                await owned(db, user_id, chat_id)
                rows = await load(
                    db,
                    chat_id,
                    after=after,
                    before=before,
                    limit=BATCH + self.budget.recent,
                    oldest=True,
                )
            candidates = (
                [t for t in rows[:BATCH] if t.seq <= target]
                if target
                else rows[: -self.budget.recent]
            )
            batch = []
            for turn in candidates:
                if turn.status in (TurnStatus.pending, TurnStatus.running) or (
                    turn.status == TurnStatus.completed and not turn.messages
                ):
                    break
                batch.append(turn)
            if not batch:
                return False
            usable = [t for t in batch if t.messages]
            if usable:
                async with asyncio.timeout(60):
                    text = await self.model.summarize(
                        text, usable, self.counter, self.budget.summary
                    )
                if not text.strip() or not fits(
                    text, self.counter, self.budget.summary
                ):
                    raise ValueError("Invalid summary output")
            first = first or batch[0].seq
            high = max(high, max(max(t.sequences) for t in batch))
            after = batch[-1].seq
            if not target or after == target:
                break
        # Lock only while publishing. An obsolete worker cannot overwrite a newer summary.
        async with self.sessions() as db, db.begin():
            await owned(db, user_id, chat_id, lock=True)
            current = await latest(db, chat_id)
            if (current.version if current else 0) != original:
                return False
            db.add(
                Summary(
                    chat_id=chat_id,
                    version=original + 1,
                    from_seq=first,
                    through_seq=after,
                    last_message_seq=high,
                    content=text,
                    summarizer=self.model.name,
                )
            )
        return True

    async def worker(self, interval: float = 10) -> None:
        cursor = None
        while True:
            try:
                async with self.sessions() as db:
                    page = await pending(db, self.budget.recent, cursor)
                for uid, cid in page:
                    try:
                        await self.advance(uid, cid)
                    except Exception as exc:  # noqa: BLE001 - isolate individual provider failures
                        log.warning("Summary deferred (%s)", type(exc).__name__)
                cursor = page[-1][1] if len(page) == 8 else None
            except Exception as exc:  # noqa: BLE001 - retry after transient scan failure
                log.warning("Summary scan deferred (%s)", type(exc).__name__)
                cursor = None
            await asyncio.sleep(0.1 if cursor else interval)
