import asyncio
import os
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.chat import service
from app.chat.models import (
    Chat,
    Citation,
    InteractionSession,
    Message,
    ToolCall,
    Turn,
    TurnStatus,
)
from app.chat.repositories.messages import history
from app.chat.schemas.message import Source
from app.core.exceptions import ConflictError, NotFoundError
from app.db.base import Base
from app.db.session import get_db
from app.main import create_app


@pytest_asyncio.fixture
async def sessions(tmp_path):
    url = os.getenv("SETU_CHAT_TEST_URL")
    if (
        url
        and not url.startswith("postgresql+asyncpg://postgres:")
        or url
        and "@127.0.0.1:" not in url
    ):
        raise ValueError("Expected a disposable local PostgreSQL URL")
    engine = create_async_engine(url or f"sqlite+aiosqlite:///{tmp_path / 'chat.db'}")
    if not url:

        @event.listens_for(engine.sync_engine, "connect")
        def keys(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")

        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def client(sessions):
    app = create_app()

    async def dependency():
        async with sessions() as db:
            yield db

    app.dependency_overrides[get_db] = dependency
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as http:
        yield http


async def account(client):
    result = await client.post(
        "/api/v1/auth/signup",
        json={
            "name": "Alice",
            "email": f"{uuid4().hex}@example.com",
            "password": "StrongPassword1",
        },
    )
    assert result.status_code == 201, result.text
    client.headers["Authorization"] = (
        "Bearer " + result.json()["tokens"]["access_token"]
    )
    return result.json()["user"]["id"]


URL = "/api/v1/chats"


@pytest.mark.asyncio
async def test_crud_and_owner_checks(client, sessions):
    assert (await client.get(URL)).status_code == 401
    uid = await account(client)
    for extra in ({"role": "assistant"}, {"user_id": uid}, {"title": "   "}):
        assert (await client.post(URL, json=extra)).status_code == 422
    for title in ("A", "B"):
        result = await client.post(URL, json={"title": title})
        assert result.status_code == 201
    first = (await client.get(URL, params={"limit": 1})).json()
    second = (
        await client.get(URL, params={"limit": 1, "cursor": first["next_cursor"]})
    ).json()
    assert [p["items"][0]["title"] for p in (first, second)] == ["B", "A"]
    assert second["next_cursor"] is None
    assert (await client.get(URL + "?cursor=oops")).status_code == 400
    cid = first["items"][0]["id"]
    path = f"{URL}/{cid}"
    assert (await client.patch(path, json={"title": "Renamed"})).json()[
        "title"
    ] == "Renamed"
    assert (await client.get(path)).json()["title"] == "Renamed"
    await account(client)
    assert (await client.get(URL)).json()["items"] == []
    assert (await client.get(path)).status_code == 404
    assert (await client.get(path + "/messages")).status_code == 404
    assert (await client.patch(path, json={"title": "X"})).status_code == 404
    assert (await client.delete(path)).status_code == 404


@pytest.mark.asyncio
async def test_history_sessions_tools_and_cascade(client, sessions):
    uid = await account(client)
    cid = UUID((await client.post(URL, json={})).json()["id"])
    async with sessions() as db:
        session = await service.start_session(db, uid, cid)
        sid = session.id
        other = await service.create(db, uid, "Other")
        with pytest.raises(NotFoundError):
            await service.accept_turn(db, uid, other.id, sid, "x", "Question")
        for i in range(50):
            turn, created = await service.accept_turn(
                db, uid, cid, sid, str(i), f"Q{i}", system_prompt="private"
            )
            assert created
            assert await service.start_turn(db, uid, cid, turn.id)
            assert not await service.start_turn(db, uid, cid, turn.id)
            if i == 0:
                for _ in range(2):
                    await service.record_tool(
                        db,
                        uid,
                        cid,
                        turn.id,
                        call_id="tool",
                        name="lookup",
                        arguments={"private": 1},
                        result={"private": 2},
                    )
            source = Source(
                title="Source", chunk_id="chunk", url="https://example.com/fees"
            )
            assert await service.finish_turn(
                db, uid, cid, turn.id, TurnStatus.completed, f"A{i}", (source,)
            )
            assert not await service.finish_turn(
                db, uid, cid, turn.id, TurnStatus.interrupted, "late"
            )
        await service.end_session(db, uid, cid, sid)
        replay, created = await service.accept_turn(db, uid, cid, sid, "49", "Q49")
        assert not created and replay.id == turn.id
        with pytest.raises(ConflictError):
            await service.accept_turn(db, uid, cid, sid, "49", "changed")
        with pytest.raises(ConflictError):
            await service.accept_turn(db, uid, cid, sid, "50", "closed")
    items = []
    params = {"limit": 13}
    while True:
        result = await client.get(f"{URL}/{cid}/messages", params=params)
        assert "private" not in result.text
        page = result.json()
        items = page["items"] + items
        if page["next_cursor"] is None:
            break
        params["cursor"] = page["next_cursor"]
    assert [m["content"] for m in items] == [
        f"{role}{i}" for i in range(50) for role in "QA"
    ]
    assert items[-1]["citations"][0]["chunk_id"] == "chunk"
    assert (await client.delete(f"{URL}/{cid}")).status_code == 204
    async with sessions() as db:
        for model in (InteractionSession, Turn, Message, ToolCall, Citation):
            assert await db.scalar(select(func.count()).select_from(model)) == 0
        assert await db.scalar(select(Chat).where(Chat.user_id == uid))


@pytest.mark.asyncio
async def test_lifecycle(client, sessions):
    uid = await account(client)
    async with sessions() as db:
        cid = (await service.create(db, uid, "demo")).id
        sid = (await service.start_session(db, uid, cid)).id
        for status in (TurnStatus.failed, TurnStatus.interrupted):
            turn, _ = await service.accept_turn(db, uid, cid, sid, status.value, "Q")
            assert await service.finish_turn(
                db,
                uid,
                cid,
                turn.id,
                status,
                "partial" if status == TurnStatus.interrupted else "",
            )
            assert not await service.start_turn(db, uid, cid, turn.id)
        page = await history(db, uid, cid, 10, None)
        assert [m.status.value for m in page.items] == [
            "failed",
            "interrupted",
            "interrupted",
        ]


@pytest.mark.asyncio
@pytest.mark.skipif(
    not os.getenv("SETU_CHAT_TEST_URL"), reason="Docker PostgreSQL row locks"
)
async def test_same_request_concurrently(client, sessions):
    uid = await account(client)
    async with sessions() as db:
        cid = (await service.create(db, uid, "demo")).id
        sid = (await service.start_session(db, uid, cid)).id

    async def send():
        async with sessions() as db:
            return await service.accept_turn(db, uid, cid, sid, "duplicate", "fees")

    results = await asyncio.gather(*(send() for _ in range(8)))
    assert sum(int(created) for _, created in results) == 1
    assert len({turn.id for turn, _ in results}) == 1
