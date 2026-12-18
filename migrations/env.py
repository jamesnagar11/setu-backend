"""Online migrations use the same async URL normalization and TLS as FastAPI."""

import asyncio

from alembic import context

from app.auth import models as auth_models  # noqa: F401
from app.chat import models as chat_models  # noqa: F401
from app.db.base import Base
from app.db.session import engine
from app.memory.summaries import model as memory_model  # noqa: F401


def migrate(connection):
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run():
    try:
        async with engine.connect() as conn:
            await conn.run_sync(migrate)
    finally:
        await engine.dispose()


asyncio.run(run())
