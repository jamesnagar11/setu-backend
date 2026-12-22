"""Run authenticated campus questions against real chat storage and the configured index."""

import argparse
import asyncio
import sys
from contextlib import AsyncExitStack, aclosing
from getpass import getpass
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from langchain_core.callbacks import BaseCallbackHandler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent.providers import ProviderError, Text, create_provider
from app.agent.providers.factory import HTTPProvider
from app.auth.service import authenticate_user
from app.chat import service
from app.chat.repositories.messages import history
from app.core.config import settings
from app.core.exceptions import AppError
from app.db.session import AsyncSessionLocal, close_db
from app.memory.service import MemoryService
from app.workflow.intent import Decision, open_classifier
from app.workflow.runtime import LazySearch, Workflow
from app.workflow.state import Event, Request

HINTS = {
    "provider_http_400": "The endpoint rejected the request. Check model compatibility with tools and generation settings.",
    "provider_http_401": "Check the API key for the selected provider.",
    "provider_http_402": "Check the provider's credit or spending limit.",
    "provider_http_403": "Check the provider's permissions and data policy.",
    "provider_http_404": "Check the model ID and whether an endpoint supports the requested features.",
    "provider_http_429": "Rate limited. Wait before retrying.",
    "provider_http_503": "No available provider capacity. Retry later.",
    "provider_output_limit": "The model ran out of output tokens. Check LLM_MAX_OUTPUT_TOKENS and MEMORY_OUTPUT_RESERVE.",
    "provider_timeout": "Generation exceeded LLM_TIMEOUT_SECONDS.",
    "provider_connection_failed": "Check connectivity to the selected provider.",
    "provider_tool_unsupported": "The model requested a tool that was not offered.",
    "provider_tool_late": "A tool request arrived after visible output. No retry was attempted.",
    "provider_tool_limit": "The model exceeded the two-call limit.",
    "provider_tool_duplicate": "The model reused a tool call ID or repeated a request.",
    "provider_tool_malformed": "The model returned invalid tool arguments or identifiers.",
    "provider_tool_oversized": "The model returned an oversized tool request.",
    "provider_tool_incomplete": "The model returned an incomplete tool request.",
    "full_evidence_exceeds_budget": "Check the model's context window and evidence budget.",
}


class NodeTimings(BaseCallbackHandler):
    """Measure overlapping graph stages without retaining any graph inputs or outputs."""

    run_inline = True
    stages: tuple[str, ...] = (
        "memory",
        "resolve_query",
        "intent",
        "dense",
        "bm25",
        "rrf",
        "rerank",
        "policy",
        "expand",
        "prepare_evidence",
        "tools",
        "finalize",
    )

    def __init__(self) -> None:
        self.intent = "unavailable"
        self.started: dict[UUID, tuple[str, float]] = {}
        self.elapsed: dict[str, float] = {}

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        name = kwargs.get("name")
        if name in self.stages:
            self.started[run_id] = (name, perf_counter())

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        entry = self.started.pop(run_id, None)
        if entry:
            name, start = entry
            if name == "intent" and isinstance(outputs, dict):
                decision = outputs.get("decision")
                if isinstance(decision, Decision):
                    self.intent = decision.intent.value
            self.elapsed[name] = self.elapsed.get(name, 0) + (perf_counter() - start)


class TimedProvider:
    """Measure the CLI's sequential turns without storing prompts or completions."""

    def __init__(self, provider: HTTPProvider):
        self.provider = provider
        self.reset()

    def reset(self) -> None:
        self.modes: list[str] = []
        self.start = perf_counter()
        self.calls = 0
        self.nodes = NodeTimings()
        self.provider_seconds = 0.0
        self.admission: float | None = None
        self.before: float | None = None
        self.first_text: float | None = None
        self.visible: float | None = None

    async def aclose(self):
        await self.provider.aclose()

    async def stream(self, messages, *, tools=()):
        start = perf_counter()
        if not self.calls:
            self.before = start - self.start
        self.calls += 1
        self.modes.append("tools offered" if tools else "answer only")
        try:
            async with aclosing(self.provider.stream(messages, tools=tools)) as events:
                async for event in events:
                    if isinstance(event, Text) and self.first_text is None:
                        self.first_text = perf_counter() - self.start
                    yield event
        finally:
            self.provider_seconds += perf_counter() - start

    async def show(self, event: Event):
        if event.kind == "started":
            self.admission = perf_counter() - self.start
        if event.kind == "text" and self.visible is None:
            self.visible = perf_counter() - self.start
        await show(event)

    def report(self):
        def ms(value):
            return "n/a" if value is None else f"{value * 1000:.0f} ms"

        total = perf_counter() - self.start
        if self.modes:
            print(f"Intent {self.nodes.intent} | generation {' -> '.join(self.modes)}")
        if self.nodes.elapsed:
            print(
                "Stages (overlap possible) "
                + " | ".join(
                    f"{name} {ms(self.nodes.elapsed[name])}"
                    for name in self.nodes.stages
                    if name in self.nodes.elapsed
                )
            )
        if self.admission is not None:
            print(f"Turn acceptance + queue {ms(self.admission)}")
        if self.first_text is not None and self.before is not None:
            print(
                f"From first provider request to first model text {ms(self.first_text - self.before)}"
            )
        print(
            f"Before LLM {ms(self.before)} | first model text {ms(self.first_text)} | "
            f"first visible answer {ms(self.visible)} | LLM streams ({self.calls}) "
            f"{ms(self.provider_seconds)} | total {ms(total)}"
        )


async def show(event: Event):
    if event.kind == "started":
        print(f"Turn {event.turn_id}\nSetu> ", end="", flush=True)
    elif event.kind == "text":
        print(event.text, end="", flush=True)
    elif event.kind == "finished":
        print()
        for index, source in enumerate(event.sources, 1):
            print(f"[{index}] {source.title} {source.url} ({source.chunk_id})")
    elif event.kind == "duplicate":
        print("Existing turn", event.turn_id, event.status)
    else:
        print(f"\nTurn failed ({event.text}).", HINTS.get(event.text, ""))


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chat", type=UUID)
    p.add_argument("--question")
    p.add_argument("--request-id", help="Retry the same question in an existing chat")
    p.add_argument("--allow-remote", action="store_true")
    p.add_argument(
        "--timings", action="store_true", help="Show per-turn latency in milliseconds"
    )
    args = p.parse_args()
    if args.request_id and not (args.question and args.chat):
        p.error("--request-id requires --chat and --question")
    if settings.LLM_PROVIDER != "ollama" and not args.allow_remote:
        p.error(
            "Remote generation sends chat context and evidence. Pass --allow-remote to authorize."
        )
    print(
        f"{settings.LLM_PROVIDER} {settings.LLM_MODEL}. Questions and answers are saved."
    )
    if settings.INTENT_ENABLED and settings.TYPESAFE_API_KEY.get_secret_value().strip():
        print(
            "TypeSafe Jev enabled. Each new question sends bounded conversation context for paid classification."
        )
    email = input("Setu email: ").strip()
    password = getpass("Password (hidden): ")
    async with AsyncExitStack() as stack:
        stack.push_async_callback(close_db)
        async with AsyncSessionLocal() as db:
            uid = (await authenticate_user(db, email, password)).id
        provider = create_provider()
        stack.push_async_callback(provider.aclose)
        timer = TimedProvider(provider) if args.timings else None
        workflow = Workflow(
            MemoryService(counter=provider.counter),
            timer or provider,
            LazySearch(stack),
            classifier=await open_classifier(stack),
        )
        async with AsyncSessionLocal() as db:
            cid = (
                args.chat
                or (await service.create(db, uid, "[Workflow] Campus questions")).id
            )
            session = await service.start_session(db, uid, cid)
        print("Chat ID:", cid, flush=True)
        try:
            while True:
                question = (
                    args.question or input("Question (/history or /quit)> ").strip()
                )
                if not question or question == "/quit":
                    break
                if question == "/history":
                    async with AsyncSessionLocal() as db:
                        page = await history(db, uid, cid, 20, None)
                    for row in page.items:
                        print(row.role, row.status.value, row.content)
                        for source in row.citations:
                            print(source.url)
                else:
                    key = args.request_id or uuid4().hex
                    print("Request ID:", key)
                    if timer:
                        timer.reset()
                    event = await workflow.run(
                        Request(uid, cid, session.id, key, question),
                        timer.show if timer else show,
                        observer=timer.nodes if timer else None,
                    )
                    if timer:
                        timer.report()
                    if args.question and event.kind == "error":
                        return 1
                if args.question:
                    break
        finally:
            async with AsyncSessionLocal() as db:
                await service.end_session(db, uid, cid, session.id)
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(asyncio.run(main()))
    except (AppError, ProviderError) as exc:
        raise SystemExit(str(exc)) from None
    except (EOFError, KeyboardInterrupt):
        print("\nStopped")
