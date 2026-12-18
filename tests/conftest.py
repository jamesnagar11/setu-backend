import os

import pytest_asyncio
from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.base import Base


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
