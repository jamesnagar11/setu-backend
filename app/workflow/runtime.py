"""One compiled graph per process. A Run is private to one invocation."""

import asyncio
from contextlib import AsyncExitStack

from langchain_core.callbacks import BaseCallbackHandler
from langsmith import tracing_context

from app.agent.providers import Provider, ProviderError
from app.chat import service
from app.chat.models import TurnStatus
from app.core.config import settings
from app.memory.service import MemoryService
from app.rag.services.retrieval import Chunk, Retriever
from app.rag.services.retrieval.hybrid import CrossEncoder
from app.rag.services.retrieval.lexical import IndexUnavailable
from app.rag.services.retrieval.retriever import verified_points

from .graph import compile_graph
from .intent import Classifier
from .nodes.evidence import ContextOverflow
from .nodes.finalize import persist
from .state import Emit, Event, Request, Run, Search


class LazySearch:
    """Open the existing retriever once, eagerly or on the first authenticated request."""

    def __init__(self, stack: AsyncExitStack):
        self.stack = stack
        self.lock = asyncio.Lock()
        self.instance: Retriever | None = None

    async def open(self) -> Retriever:
        async with self.lock:
            if self.instance is None:
                self.instance = await self.stack.enter_async_context(Retriever.open())
            return self.instance

    async def dense(self, query: str, k: int) -> tuple[list[float], list[Chunk]]:
        return await (await self.open()).dense(query, k)

    async def sparse(self, query: str, k: int) -> list[Chunk]:
        return await (await self.open()).sparse(query, k)

    async def expand(
        self,
        anchors: list[Chunk],
        vector: list[float],
        context_size: int,
        *,
        relations: tuple[str, ...],
        forward: bool,
    ) -> list[Chunk]:
        return await (await self.open()).expand(
            anchors, vector, context_size, relations=relations, forward=forward
        )


class Workflow:
    def __init__(
        self,
        memory: MemoryService,
        provider: Provider,
        search: Search,
        *,
        timeout: float = settings.WORKFLOW_TIMEOUT_SECONDS,
        classifier: Classifier | None = None,
    ):
        self.classifier = classifier
        self.memory = memory
        self.provider = provider
        self.search = search
        self.ranker = CrossEncoder()
        self.graph = compile_graph()
        self.slots = asyncio.Semaphore(settings.WORKFLOW_CONCURRENCY)
        self.timeout = timeout

    async def run(
        self,
        request: Request,
        emit: Emit,
        *,
        observer: BaseCallbackHandler | None = None,
    ) -> Event:
        """The caller supplies a verified identity and awaits each public event."""
        # Authorize and claim in one short transaction before entering LangGraph.
        snapshot = None
        async with self.memory.sessions() as db:
            args = (
                request.user_id,
                request.chat_id,
                request.session_id,
                request.request_id,
                request.question,
            )
            if db.get_bind().dialect.name == "postgresql":
                async with db.begin():
                    turn, before = await service.claim_request(db, *args)
                    created = before is not None
                    if before is not None:
                        snapshot = await self.memory.accepted_snapshot(
                            db, request.chat_id, before, request.question
                        )
            else:
                turn, created = await service.accept_turn(db, *args, claim=True)
        if not created:
            event = Event("duplicate", turn.id, status=turn.status)
            await emit(event)
            return event
        run = Run(
            request,
            self.memory,
            self.search,
            self.provider,
            emit,
            turn.id,
            self.ranker,
            self.classifier,
            admitted_snapshot=snapshot,
        )
        try:
            async with asyncio.timeout(self.timeout), self.slots:
                await emit(Event("started", turn.id))
                with tracing_context(enabled=False), verified_points():
                    result = await self.graph.ainvoke(
                        {},
                        context=run,
                        config={"callbacks": [observer]} if observer else None,
                    )
        except asyncio.CancelledError:
            await persist(run, TurnStatus.interrupted)
            raise
        except Exception as exc:  # noqa: BLE001 - persist the failure without publishing provider or database details
            await persist(run, TurnStatus.failed)
            if isinstance(exc, TimeoutError):
                reason = "deadline"
            elif isinstance(exc, ProviderError):
                reason = exc.public_code
            elif isinstance(exc, IndexUnavailable):
                reason = "rebuild_bm25_index"
            elif isinstance(exc, ContextOverflow):
                reason = "full_evidence_exceeds_budget"
            elif isinstance(exc, ValueError):
                reason = "invalid_input_or_context"
            else:
                reason = "workflow_failed"
            event = Event("error", turn.id, reason, status=TurnStatus.failed)
        else:
            if not result["completed"]:
                event = Event("error", turn.id, "turn_already_closed")
            else:
                event = Event(
                    "finished",
                    turn.id,
                    sources=tuple(run.sources),
                    status=TurnStatus.completed,
                )
        await emit(event)
        return event
