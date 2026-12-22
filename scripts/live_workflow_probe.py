"""Measure actual turn latency on a disposable schema in configured PostgreSQL."""

import argparse
import asyncio
import hashlib
import json
import sys
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import numpy as np
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent.providers import Finished, Text, create_provider
from app.auth.models import User
from app.chat import service
from app.core.config import settings
from app.db.base import Base
from app.db.session import engine
from app.memory.service import MemoryService
from app.rag.services.retrieval import Retriever
from app.workflow.intent import open_classifier
from app.workflow.runtime import Workflow
from app.workflow.state import Request
from scripts.workflow_check import NodeTimings

# Excerpts are test labels from the original snapshot. Only q enters the graph.
CASES = (
    (
        "Under the B.Tech ordinance, can I register for semester five with an uncleared first-year course?",
        ("first-year courses", "5th Semester"),
    ),
    ("एनसीसी किस मंत्रालय के अधीन काम करती है?", ("Ministry of Defence",)),
    ("Iske kitne state directorates hain?", ("17 State Directorates",)),
    (
        "Actually, M.Tech brochure ke hisaab se non-GATE students ko financial assistance milti hai?",
        ("Non-Gate Students", "not be offered"),
    ),
    (
        "And what about sponsored candidates?",
        ("Sponsored/Self-financed", "NOT eligible"),
    ),
)


@asynccontextmanager
async def isolated():
    # Never use search_path fallback or any existing schema. Names are generated
    # locally, and drop has no cascade. No account or existing chat is read.
    if engine.dialect.name != "postgresql":
        raise ValueError("PostgreSQL required")
    name = "setu_probe_" + uuid4().hex
    scoped = engine.execution_options(schema_translate_map={None: name})
    async with scoped.begin() as conn:
        await conn.execute(CreateSchema(name))
        await conn.run_sync(Base.metadata.create_all, checkfirst=False)
    try:
        yield async_sessionmaker(scoped, expire_on_commit=False)
    finally:
        async with scoped.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all, checkfirst=False)
            await conn.execute(DropSchema(name))
        print("Disposable schema removed.", flush=True)


LIVE_QUESTIONS = (
    "I still have a backlog from first year. Does the B.Tech ordinance let me sign up for fifth semester courses?",
    "एनसीसी भारत सरकार के किस मंत्रालय के अंतर्गत आती है?",
    "Aur iske state directorates total kitne hain?",
    "M.Tech brochure mein bina GATE wale regular students ko financial assistance milegi kya?",
    "And what about the sponsored ones?",
)


class Observe(NodeTimings):
    reason = "disabled"
    linked = 0
    dependent: bool | None = None

    def on_chain_end(self, outputs, *, run_id, **kw):
        name = self.started.get(run_id, (None,))[0]
        if name == "intent":
            self.reason = outputs["decision"].reason
            self.dependent = outputs["decision"].dependent
        if name == "policy":
            self.linked = len(outputs["selected_turns"])
        super().on_chain_end(outputs, run_id=run_id, **kw)


class Probe:
    def __init__(self, provider):
        self.provider = provider
        self.counter = provider.counter

    async def aclose(self):
        await self.provider.aclose()

    def reset(self, live):
        self.admission = self.before = self.first = self.visible = None
        self.calls = self.queries = 0
        self.docs = []
        self.output = ""
        self.live = live
        self.start = perf_counter()

    def count(self, *args):
        if self.before is None:
            self.queries += 1

    def elapsed(self):
        return round((perf_counter() - self.start) * 1000)

    async def receive(self, e):
        if e.kind == "started":
            self.admission = self.elapsed()
        elif e.kind == "text":
            self.visible = self.visible or self.elapsed()
            self.output += e.text

    async def stream(self, messages, *, tools=()):
        self.calls += 1
        if self.before is None:
            self.before = self.elapsed()
            self.docs = json.loads(messages[-1].content)["evidence"]
        if not self.live:
            yield Text("UNKNOWN: Timing probe.")
            yield Finished("stop")
            return
        async with aclosing(self.provider.stream(messages, tools=tools)) as events:
            async for part in events:
                if isinstance(part, Text) and self.first is None:
                    self.first = self.elapsed()
                yield part


PILOT_CASES = (
    (
        "Um how much is a guest house room for one day, does that cover GST?",
        ("1,000", "excluding GST"),
    ),
    ("Aur wahan kitne AC rooms hain?", ("9 air-conditioned",)),
    ("कैंपस में एटीएम किस बिल्डिंग में है?", ("Academic Building",)),
    (
        "Anti ragging ke liye affidavit ka printout dena hai ya online chalega?",
        ("online", "printed"),
    ),
    (
        "Which actuators can we try out in the mechatronics lab?",
        ("hydraulic", "pneumatic"),
    ),
)


async def measure(live, generation_only, limit):
    if settings.LLM_PROVIDER != "openrouter" or (
        settings.LLM_MODEL != "openrouter/free"
        and not settings.LLM_MODEL.endswith(":free")
    ):
        raise ValueError(
            "Select openrouter/free or an explicit :free model for this probe"
        )
    async with AsyncExitStack() as stack:
        provider = create_provider()
        stack.push_async_callback(provider.aclose)
        probe = Probe(provider)
        classifier = (
            await open_classifier(stack) if live and not generation_only else None
        )
        if live and not generation_only and not classifier:
            raise ValueError("Configure TypeSafe before a live run")
        search = await stack.enter_async_context(Retriever.open())
        sessions = await stack.enter_async_context(isolated())
        graph = Workflow(MemoryService(sessions, counter=probe.counter), probe, search)
        async with sessions() as db:
            user = User(
                name="Benchmark",
                email="setu@example.invalid",
                hashed_password="unused",
                is_active=False,
            )
            db.add(user)
            await db.commit()
            chat = await service.create(db, user.id, "Probe")
            session = await service.start_session(db, user.id, chat.id)
        event.listen(engine.sync_engine, "before_cursor_execute", probe.count)
        stack.callback(
            event.remove, engine.sync_engine, "before_cursor_execute", probe.count
        )
        warm = []
        completions = covered = 0
        print(
            "OpenRouter",
            settings.LLM_MODEL,
            "Jev",
            bool(classifier),
            "live generation",
            live,
            flush=True,
        )
        cases = (
            [(q, keys) for q, (_, keys) in zip(LIVE_QUESTIONS, CASES, strict=True)]
            if live
            else list(CASES)
        )
        from app.rag.corpus import corpus

        if corpus.SETU_CORPUS == "pilot-v6":
            cases = list(PILOT_CASES)
        cases = cases[:limit]
        for i, (question, keys) in enumerate(
            [("What is the campus postal address?", ()), *cases], -1
        ):
            if i == 0:
                graph.classifier = classifier
                async with sessions() as db:
                    chat = await service.create(db, user.id, "Multilingual")
                    session = await service.start_session(db, user.id, chat.id)
            req = Request(user.id, chat.id, session.id, uuid4().hex, question)
            obs = Observe()
            probe.reset(live and i >= 0)
            result = await graph.run(req, probe.receive, observer=obs)
            times = {k: round(1000 * v) for k, v in obs.elapsed.items()}
            if i >= 0 and probe.before is not None:
                warm.append(probe.before)
            body = " ".join(
                " ".join(doc["text"].split()) for doc in probe.docs
            ).casefold()
            has_excerpt = all(k.casefold() in body for k in keys)
            if i >= 0:
                completions += result.kind == "finished"
                covered += has_excerpt
            print(
                json.dumps(
                    {
                        "case": i,
                        "live": probe.live,
                        "intent": obs.intent,
                        "decision": obs.reason,
                        "linked": obs.linked,
                        "dependent": obs.dependent,
                        "admission": probe.admission,
                        "sql": probe.queries,
                        "stages": times,
                        "before": probe.before,
                        "first": probe.first,
                        "visible": probe.visible,
                        "total": probe.elapsed(),
                        "calls": probe.calls,
                        "status": result.kind,
                        "error": result.text if result.kind == "error" else "",
                        "docs": len(probe.docs),
                        "evidence_hash": hashlib.sha256(
                            json.dumps(probe.docs, sort_keys=True).encode()
                        ).hexdigest()[:20],
                        "prefetch": settings.SEARCH_PREFETCH_SUPPORT,
                        "has_excerpts": has_excerpt,
                        "answer": probe.output[:360] if probe.live else "",
                        "cites": [s.chunk_id[:6] for s in result.sources],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        print(
            "Completed",
            completions,
            "of",
            len(cases),
            "expected excerpts",
            covered,
            "of",
            len(cases),
        )
        if warm:
            print(
                "warm pre-LLM ms",
                warm,
                "median",
                median(warm),
                "p95",
                round(np.percentile(warm, 95)),
                "<1.5s",
                sum(x < 1500 for x in warm),
                "<2s",
                sum(x < 2000 for x in warm),
                flush=True,
            )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote-db",
        action="store_true",
        required=True,
        help="Create and remove a unique disposable schema on configured PostgreSQL",
    )
    parser.add_argument(
        "--limit",
        type=int,
        choices=range(1, len(CASES) + 1),
        default=len(CASES),
        help="Run only this many questions after warmup",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-prefetch",
        action="store_true",
        help="Two separate synthetic chats with the same prompts, no model calls",
    )
    mode.add_argument(
        "--generation-only",
        action="store_true",
        help="Use OpenRouter free without paid Jev calls",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Send five synthetic questions to Jev (paid) and campus evidence to OpenRouter free",
    )
    try:
        args = parser.parse_args()
        if args.compare_prefetch:
            original = settings.SEARCH_PREFETCH_SUPPORT
            try:
                for enabled in (False, True):
                    settings.SEARCH_PREFETCH_SUPPORT = enabled
                    print("Prefetch", enabled, flush=True)
                    await measure(False, False, args.limit)
            finally:
                settings.SEARCH_PREFETCH_SUPPORT = original
            return
        await measure(
            args.live or args.generation_only, args.generation_only, args.limit
        )
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
