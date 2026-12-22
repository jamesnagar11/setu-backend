"""Read-only campus search and real workflow. No paid classifier or generator calls."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent.providers import Finished, Text
from app.auth.models import User
from app.chat import service
from app.db.base import Base
from app.memory.context.budget import DEFAULT_COUNTER, Counter
from app.memory.service import MemoryService
from app.rag.services.retrieval import Retriever
from app.workflow.intent import Decision, Intent
from app.workflow.runtime import Workflow
from app.workflow.state import Request
from scripts.ingestion_experiment import CASES
from scripts.test_chats_postgres import disposable_postgres
from scripts.workflow_check import NodeTimings

INTENTS = [Intent.LIST] * 3 + [
    Intent.FACT,
    Intent.FACT,
    Intent.FACT,
    Intent.LIST,
    Intent.DOCUMENT,
    Intent.FACT,
    Intent.FACT,
    Intent.TIME,
    Intent.FACT,
]
# Keep these additional annotations separate from the chunking development set.
VALIDATION = [
    (
        "What equipment does the empanelled hospital need in its ambulance?",
        "/Medical_IIITBH_Empanelment.pdf",
        ("ambulance", "oxygen"),
        Intent.FACT,
    ),
    (
        "anti ragging ka toll free helpline number kya hai?",
        "/ARC_AND_ARS.pdf",
        ("1800-180-5522",),
        Intent.FACT,
    ),
    (
        "When was the MoU signing with the Bajaj Auto Foundation announced on campus?",
        "iiitbh.ac.in/",
        ("February", "BAJAJ"),
        Intent.TIME,
    ),
    (
        "इस कॉलेज में कौन सी ब्रांच हैं?",
        "/btech-admission",
        ("(ECE)", "(CSE)", "(MNC)"),
        Intent.LIST,
    ),
    (
        "Can my family stay back home when I come for physical reporting?",
        "/btech-admission",
        ("parents/guardians", "not mandatory"),
        Intent.FACT,
    ),
    (
        "Where's the, uh, leave form for the hostel?",
        "/academic-form",
        ("Hostel Leave Form",),
        Intent.DOCUMENT,
    ),
]
PROBES = [
    ("Which companies recruit students from IIIT Bhagalpur?", Intent.LIST),
    ("How can I get a transcript?", Intent.PROCEDURE),
    ("Who is the placement coordinator?", Intent.FACT),
    ("Compare first semester fees for GEN and SC categories", Intent.COMPARE),
    (
        "I need a hostel and an education loan. Which documents are required?",
        Intent.MULTI,
    ),
    ("Hello there", Intent.OTHER),
]
NEGATIVE_CONTROLS = [
    ("Which modules are included in course XY98762?", Intent.LIST),
    ("Where can students collect tickets for the underwater observatory?", Intent.FACT),
    ("When does the campus lunar shuttle depart?", Intent.TIME),
]


class Inspect(NodeTimings):
    def on_chain_end(self, outputs, *, run_id, **kwargs):
        name = self.started.get(run_id, (None,))[0]
        if name == "policy":
            self.anchors = outputs["selected"]
            self.weak = outputs["weak_matches"]
        if name == "prepare_evidence":
            self.evidence = outputs["evidence"]
        super().on_chain_end(outputs, run_id=run_id, **kwargs)


class Replay:
    counter: Counter = DEFAULT_COUNTER
    intent = Intent.OTHER
    start: float

    async def aclose(self) -> None:
        pass

    async def classify(self, question, history):
        return Decision(self.intent, 1.0, "manual")

    async def stream(self, messages, *, tools=()):
        self.elapsed = perf_counter() - self.start
        self.docs = json.loads(messages[-1].content)["evidence"]
        yield Text("UNKNOWN: Benchmark only.")
        yield Finished("stop")


async def discard(event):
    pass


async def run(sessions, search):
    fixture = Replay()
    graph = Workflow(MemoryService(sessions), fixture, search, classifier=fixture)
    async with sessions() as db:
        user = User(
            name="Benchmark", email="audit@example.org", hashed_password="unused"
        )
        db.add(user)
        await db.commit()
    cases = [(*case, intent) for case, intent in zip(CASES, INTENTS, strict=True)]
    cases.extend(VALIDATION)
    cases.extend((q, "", (), intent) for q, intent in PROBES)
    controls_start = len(cases)
    cases.extend((q, "", (), intent) for q, intent in NEGATIVE_CONTROLS)
    abstentions = 0
    stage_times: dict[str, list[float]] = {}
    times = []
    ranks = []
    for i, (q, suffix, keys, intent) in enumerate([cases[0], *cases], -1):
        async with sessions() as db:
            chat = await service.create(db, user.id, "Benchmark")
            session = await service.start_session(db, user.id, chat.id)
        req = Request(user.id, chat.id, session.id, uuid4().hex, q)
        observer = Inspect()
        fixture.intent = intent
        fixture.start = perf_counter()
        result = await graph.run(req, discard, observer=observer)
        if result.kind != "finished":
            raise RuntimeError(f"Question {i} failed: {result.text}")
        rank = next(
            (
                j
                for j, d in enumerate(fixture.docs, 1)
                if keys
                and observer.evidence[d["id"]]
                .chunk.metadata["source_url"]
                .endswith(suffix)
                and all(s in d["text"] for s in keys)
            ),
            0,
        )
        if i >= controls_start and not fixture.docs:
            abstentions += 1
        if i >= 0:
            for name in (
                "memory",
                "dense",
                "bm25",
                "rerank",
                "expand",
                "prepare_evidence",
            ):
                stage_times.setdefault(name, []).append(observer.elapsed[name] * 1000)
            times.append(fixture.elapsed * 1000)
            if keys:
                ranks.append(rank)
        stages = {
            n: round(t * 1000)
            for n, t in observer.elapsed.items()
            if n in ("dense", "bm25", "rerank", "expand")
        }
        print(
            i,
            "pre-LLM ms",
            round(fixture.elapsed * 1000),
            stages,
            "evidence rank",
            rank if keys else "unlabelled",
            "anchors" if observer.anchors else "weak only",
            [
                (h.id[:6], round(h.support_score or 0, 2))
                for h in observer.anchors or observer.weak
            ],
            flush=True,
        )
    print(
        "warm n",
        len(times),
        "p50/p95/max ms",
        np.percentile(times, [50, 95, 100]).round(),
        "under 2s",
        sum(t < 2000 for t in times),
    )
    print(
        "median stage ms (overlapping)",
        {k: round(float(np.median(v))) for k, v in stage_times.items()},
    )
    print(
        "negative controls with no citable evidence",
        abstentions,
        "of",
        len(NEGATIVE_CONTROLS),
    )
    for name, group in (
        ("development", ranks[: len(CASES)]),
        ("validation", ranks[len(CASES) :]),
    ):
        print(
            name,
            len(group),
            "hit@5",
            sum(0 < r <= 5 for r in group),
            "any",
            sum(bool(r) for r in group),
        )


async def main(url):
    engine = create_async_engine(url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with Retriever.open() as search:
            await run(async_sessionmaker(engine, expire_on_commit=False), search)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--postgres",
        action="store_true",
        help="Use a disposable PostgreSQL 16 container instead of in-memory SQLite",
    )
    if parser.parse_args().postgres:
        with disposable_postgres() as (_, server):
            asyncio.run(main(f"{server}/postgres"))
    else:
        asyncio.run(main("sqlite+aiosqlite:///:memory:"))
