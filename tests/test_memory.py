import asyncio
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import func, select

from app.auth.models import User
from app.chat import service
from app.chat.models import Message
from app.chat.models import TurnStatus as Status
from app.core.exceptions import NotFoundError
from app.memory.context.budget import Budget, Counter
from app.memory.context.builder import build
from app.memory.service import MemoryService
from app.memory.summaries.repository import latest
from app.memory.summaries.service import Preview


@pytest_asyncio.fixture
async def chat(sessions):
    async with sessions() as db:
        u = User(email=f"{uuid4()}@example.org", name="Demo", hashed_password="unused")
        db.add(u)
        await db.commit()
        c = await service.create(db, u.id, "Test")
        sid = (await service.start_session(db, u.id, c.id)).id

    async def ask(question, status=Status.completed, answer="ok", tool=False):
        async with sessions() as db:
            t, _ = await service.accept_turn(
                db, u.id, c.id, sid, str(uuid4()), question, system_prompt="obsolete"
            )
            await service.start_turn(db, u.id, c.id, t.id)
            if tool:
                await service.record_tool(
                    db,
                    u.id,
                    c.id,
                    t.id,
                    call_id="tool1",
                    name="file",
                    arguments={"file": 1},
                    result={"name": "pdf"},
                )
            if status != Status.running:
                await service.finish_turn(db, u.id, c.id, t.id, status, answer)
            return t.id

    return (u.id, c.id), ask


@pytest.mark.asyncio
async def test_followups(sessions, chat):
    ids, ask = chat
    memory = MemoryService(sessions)
    await ask("BTech hostel fees?", tool=True)
    ctx = await memory.prepare(
        *ids, system="sys", question="Is mess included?", evidence=("ref",)
    )
    assert ctx.retrieval_query == "Is mess included?"
    assert "obsolete" not in str(ctx.messages)
    assert (
        ctx.messages[2]["tool_call"]["id"] == ctx.messages[3]["tool_call_id"] == "tool1"
    )
    assert ctx.messages[3]["result"] == {"name": "pdf"}
    assert ctx.evidence == ("ref",) and not any(
        "evidence" in str(m) for m in ctx.messages
    )
    narrow = MemoryService(sessions, budget=Budget(history=100))
    ctx = await narrow.prepare(*ids, system="sys", question="And mess?")
    assert len(ctx.messages) == 2 and ctx.omitted
    ctx = await memory.prepare(*ids, system="sys", question="What about placements?")
    assert ctx.retrieval_query == "What about placements?" and len(ctx.messages) > 2
    await ask("Placement stats?")
    ctx = await memory.prepare(*ids, system="sys", question="What about last year?")
    # Raw memory no longer guesses topics. The workflow resolves the query.
    assert ctx.retrieval_query == "What about last year?"
    assert "Placement stats?" in str(ctx.messages)


@pytest.mark.asyncio
async def test_isolation_and_lifecycle(sessions, chat):
    ids, ask = chat
    mem = MemoryService(sessions)
    await ask("bad", Status.failed, "failed answer")
    await ask("unfinished", Status.running)
    await ask("try", Status.interrupted, "partial")
    tid = await ask("current")
    await ask("later")
    ctx = await mem.prepare(*ids, system="sys", current_turn_id=tid)
    assert [m["content"] for m in ctx.messages] == [
        "sys",
        "try",
        "[Response interrupted]",
        "current",
    ]
    async with sessions() as db:
        other = await service.create(db, ids[0], "other")
    with pytest.raises(NotFoundError):
        await mem.prepare(ids[0], other.id, system="sys", current_turn_id=tid)
    with pytest.raises(NotFoundError):
        await mem.prepare(-1, ids[1], system="sys", question="Who?")
    with pytest.raises(NotFoundError):
        await mem.summaries.advance(-1, ids[1])
    with pytest.raises(ValueError):
        await mem.prepare(*ids, system="sys", question="double", current_turn_id=tid)


@pytest.mark.asyncio
async def test_incremental_and_rebuild(sessions, chat):
    ids, ask = chat
    mem = MemoryService(sessions, budget=Budget(recent=2))
    first = await ask("first", tool=True)
    for i in range(11):
        await ask(f"question {i}")
    assert await mem.summaries.advance(*ids)
    assert await mem.summaries.advance(*ids)
    assert not await mem.summaries.advance(*ids)
    ctx = await mem.prepare(*ids, system="sys", question="new")
    assert ctx.summary_version == 2 and ctx.tokens["summary"] <= 600
    assert ctx.messages[-5]["content"] == "question 9"
    assert "question 8" in ctx.messages[1]["content"]
    assert "tool1" not in str(ctx.messages)
    assert await mem.summaries.advance(*ids, regenerate=True)
    async with sessions() as db:
        summary = await latest(db, ids[1])
        assert summary.version == 3 and summary.through_seq == ctx.history_after
        assert (
            await db.scalar(
                select(func.count())
                .select_from(Message)
                .where(Message.chat_id == ids[1])
            )
            == 38
        )
    old = await mem.prepare(*ids, system="sys", current_turn_id=first)
    assert old.summary_version is None and len(old.messages) == 2


@pytest.mark.asyncio
async def test_stale_worker_and_nonblocking_read(sessions, chat):
    ids, ask = chat
    started, release = asyncio.Event(), asyncio.Event()

    class Slow(Preview):
        async def summarize(self, *args):
            started.set()
            await release.wait()
            return "stale"

    await ask("old")
    await ask("recent")
    budget = Budget(recent=1)
    slow = MemoryService(sessions, budget=budget, summarizer=Slow())
    task = asyncio.create_task(slow.summaries.advance(*ids))
    await asyncio.wait_for(started.wait(), 5)
    try:
        ctx = await slow.prepare(*ids, system="sys", question="now")
        assert ctx.summary_version is None and ctx.omitted
        assert await MemoryService(sessions, budget=budget).summaries.advance(*ids)
    finally:
        release.set()
    assert not await task
    async with sessions() as db:
        assert (await latest(db, ids[1])).version == 1


@pytest.mark.asyncio
async def test_restart_after_failure(sessions, chat):
    ids, ask = chat

    class Broken(Preview):
        async def summarize(self, *args):
            raise RuntimeError("offline")

    t = await ask("wait", Status.running)
    await ask("ready")
    budget = Budget(recent=1)
    mem = MemoryService(sessions, budget=budget, summarizer=Broken())
    assert not await mem.summaries.advance(*ids)
    async with sessions() as db:
        await service.finish_turn(db, *ids, t, Status.completed, "done")
    with pytest.raises(RuntimeError):
        await mem.summaries.advance(*ids)
    restarted = MemoryService(sessions, budget=budget)
    worker = asyncio.create_task(restarted.summaries.worker(0.02))
    try:
        async with asyncio.timeout(10):
            while True:
                async with sessions() as db:
                    summary = await latest(db, ids[1])
                if summary:
                    assert summary.version == 1 and "done" in summary.content
                    break
                await asyncio.sleep(0.02)
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


def test_counting_and_oversized_input():
    opts = {
        "system": "sys",
        "question": "कितना?",
        "recent": [],
        "evidence": ("x" * 9999, "small"),
    }
    b = Budget(window=300, output=64)
    ctx = build(**opts, budget=b)
    assert ctx.tokens["input"] <= 236 and "evidence:0" in ctx.omitted
    custom = Counter(name="test", chat_template=lambda messages: len(messages) * 20)
    assert build(**opts, counter=custom, budget=b).tokens["input"] == 40 + len(
        '"small"'
    )
    with pytest.raises(ValueError):
        build(system="sys", question="ह" * 100, recent=[], budget=b)


@pytest.mark.asyncio
async def test_interleaved_turn_does_not_leak_future_answer(sessions, chat):
    ids, ask = chat
    first = await ask("question A", Status.running)
    second = await ask("question B")
    async with sessions() as db:
        await service.finish_turn(db, *ids, first, Status.completed, "late answer")
    memory = MemoryService(sessions, budget=Budget(recent=1))
    assert await memory.summaries.advance(*ids)
    ctx = await memory.prepare(*ids, system="sys", current_turn_id=second)
    assert ctx.summary_version is None
    assert [m["content"] for m in ctx.messages] == ["sys", "question B"]


@pytest.mark.asyncio
async def test_inspection_cli(sessions, monkeypatch, capsys):
    import json
    import sys

    from app.core.security import hash_password_async
    from scripts import inspect_memory, sample_chat

    email = f"{uuid4()}@example.org"
    password = uuid4().hex
    async with sessions() as db:
        db.add(
            User(
                email=email,
                name="Demo",
                hashed_password=await hash_password_async(password),
            )
        )
        await db.commit()

    async def noop():
        pass

    monkeypatch.setattr("builtins.input", lambda _: email)
    for module in (sample_chat, inspect_memory):
        monkeypatch.setattr(module, "AsyncSessionLocal", sessions)
        monkeypatch.setattr(module, "getpass", lambda _: password)
        monkeypatch.setattr(module, "close_db", noop)
    monkeypatch.setattr(
        inspect_memory, "MemoryService", lambda: MemoryService(sessions)
    )
    monkeypatch.setattr(sys, "argv", ["sample_chat", "--memory", "hostel"])
    await sample_chat.main()
    cid = capsys.readouterr().out.split("Sample chat ID: ")[1].splitlines()[0]
    monkeypatch.setattr(
        sys,
        "argv",
        ["inspect_memory", cid, "--question", "Is mess included?", "--summarize"],
    )
    await inspect_memory.main()
    result = json.loads(capsys.readouterr().out)
    assert (
        result["summary_version"] and result["retrieval_query"] == "Is mess included?"
    )
    assert (
        result["tokens"]["input"] + result["tokens"]["output_reserve"]
        <= result["tokens"]["window"]
    )


@pytest.mark.asyncio
async def test_provider_summary_published_atomically(sessions, chat):
    import httpx

    from app.agent.providers import ProviderError, create_provider
    from app.core.config import settings
    from app.memory.summaries.llm import LLMSummarizer

    ids, ask = chat
    await ask("hostel", tool=True)
    await ask("recent")

    def handle(req):
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion"]})
        assert b"tool1" not in req.content and b"hostel" in req.content
        if broken:
            return httpx.Response(200, text='{"message":{"content":"partial"}}\n')
        return httpx.Response(
            200, text='{"message":{"content":"Hostel question"},"done":true}\n'
        )

    broken = False
    cfg = settings.model_copy(update={"LLM_PROVIDER": "ollama"})
    provider = create_provider(cfg, transport=httpx.MockTransport(handle))
    try:
        memory = MemoryService(
            sessions,
            budget=Budget(recent=1),
            counter=provider.counter,
            summarizer=LLMSummarizer(provider, "test-model", 4096),
        )
        assert await memory.summaries.advance(*ids)
        broken = True
        with pytest.raises(ProviderError):
            await memory.summaries.advance(*ids, regenerate=True)
        async with sessions() as db:
            summary = await latest(db, ids[1])
            assert summary.version == 1 and summary.summarizer == "test-model"
            assert summary.content == "Hostel question"
    finally:
        await provider.aclose()
