from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict
from uuid import UUID

from app.agent.providers import Message, Provider, ToolCall
from app.chat.models import TurnStatus
from app.chat.schemas.message import Source
from app.memory.service import MemoryService, Snapshot
from app.rag.services.retrieval import Chunk
from app.rag.services.retrieval.hybrid import CrossEncoder

from .intent import Classifier, Decision
from .policy import Policy


class Search(Protocol):
    async def dense(self, query: str, k: int) -> tuple[list[float], list[Chunk]]: ...
    async def sparse(self, query: str, k: int) -> list[Chunk]: ...
    async def expand(
        self,
        anchors: list[Chunk],
        vector: list[float],
        context_size: int,
        *,
        relations: tuple[str, ...],
        forward: bool,
    ) -> list[Chunk]: ...


@dataclass(frozen=True)
class Request:
    user_id: int
    chat_id: UUID
    session_id: UUID
    request_id: str
    question: str


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "started", "tool_start", "tool_end", "text", "finished", "duplicate", "error"
    ]
    turn_id: UUID
    text: str = ""
    sources: tuple[Source, ...] = ()
    status: TurnStatus | None = None
    tool_name: str = ""


type Emit = Callable[[Event], Awaitable[None]]


@dataclass(frozen=True)
class Evidence:
    source: Source | None
    chunk: Chunk
    parent: str | None


class Ranked(TypedDict):
    vector: list[float]
    ranked: list[Chunk]


class State(TypedDict, total=False):
    snapshot: Snapshot
    query: str
    hits: list[Chunk]
    messages: list[Message]
    evidence: dict[int, Evidence]
    changed_terms: list[tuple[str, ...]]
    documents: dict[int, str]
    vector: list[float]
    dense_hits: list[Chunk]
    sparse_hits: list[Chunk]
    candidates: list[Chunk]
    selected: list[Chunk]
    weak_matches: list[Chunk]
    selected_turns: list[int]
    ranked: list[Chunk]
    decision: Decision
    policy: Policy
    clarification_depth: int
    omitted: int
    requests: list[ToolCall]
    calls: int
    seen_calls: list[str]
    repeat: bool
    completed: bool


@dataclass
class Run:
    request: Request
    memory: MemoryService
    search: Search
    provider: Provider
    emit: Emit
    turn_id: UUID
    ranker: CrossEncoder
    classifier: Classifier | None = None
    admitted_snapshot: Snapshot | None = None
    workflow_context: dict = field(default_factory=dict)
    text: str = ""
    sources: list[Source] = field(default_factory=list)

    async def publish(self, delta: str, sources: list[Source]) -> None:
        await self.emit(Event("text", self.turn_id, delta, tuple(sources)))
        self.text += delta
        self.sources = sources
