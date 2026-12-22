import logging
import socket
import ssl
from collections.abc import AsyncIterator
from time import monotonic
from typing import Any, cast
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import dns.resolver
from sqlalchemy import Table, event
from sqlalchemy.exc import DisconnectionError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings

logger = logging.getLogger(__name__)
_orig_getaddrinfo = socket.getaddrinfo


def _install_db_dns_fallback(db_host: str | None) -> None:
    """Fall back to public DNS for db_host if local OS DNS fails to resolve it."""
    if not db_host:
        return

    def _getaddrinfo_with_fallback(
        host: Any,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[Any]:
        try:
            return _orig_getaddrinfo(host, port, family, type, proto, flags)
        except socket.gaierror:
            if host != db_host:
                raise
            resolver = dns.resolver.Resolver(configure=False)
            resolver.nameservers = ["8.8.8.8", "1.1.1.1"]
            ip = str(resolver.resolve(db_host, "A")[0])
            logger.warning(
                "OS DNS failed for %s; resolved via public DNS fallback (%s).",
                db_host,
                ip,
            )
            return _orig_getaddrinfo(ip, port, family, type, proto, flags)

    socket.getaddrinfo = _getaddrinfo_with_fallback


def _prepare_async_database_config(raw_url: str) -> tuple[str, dict[str, Any]]:
    """Normalize Postgres URLs for asyncpg while preserving other drivers (e.g. SQLite)."""
    parsed = urlparse(raw_url)
    connect_args: dict[str, Any] = {}

    if parsed.scheme in ("postgresql", "postgres", "postgresql+asyncpg"):
        _install_db_dns_fallback(parsed.hostname)
        scheme = "postgresql+asyncpg"
        query_params = parse_qs(parsed.query)

        ssl_mode = query_params.pop("sslmode", [None])[0]
        # asyncpg rejects psycopg-style channel_binding query param
        query_params.pop("channel_binding", None)

        if ssl_mode in ("require", "verify-ca", "verify-full"):
            connect_args["ssl"] = ssl.create_default_context()

        clean_query = urlencode(query_params, doseq=True)
        normalized_url = urlunparse(parsed._replace(scheme=scheme, query=clean_query))
        return normalized_url, connect_args

    return raw_url, connect_args


database_url, connect_args = _prepare_async_database_config(settings.DATABASE_URL)

engine_kwargs: dict[str, Any] = {
    "echo": settings.DB_ECHO,
    "pool_pre_ping": not database_url.startswith("postgresql+asyncpg:"),
    "hide_parameters": True,
    "connect_args": connect_args,
}

if not database_url.startswith("sqlite"):
    engine_kwargs["pool_size"] = 5
    engine_kwargs["max_overflow"] = 10

engine = create_async_engine(database_url, **engine_kwargs)


def ping_postgres(connection, record, proxy):
    """One unprepared, implicit statement. No transaction state survives checkout."""
    import asyncpg

    driver = connection.driver_connection
    if driver.is_closed():
        raise DisconnectionError("Closed PostgreSQL connection")
    # A successful reset just proved liveness. Avoid another round trip on
    # hot connections, but always check an idle or unrecognized connection.
    if monotonic() - record.info.get("checked_in", float("-inf")) < 5:
        return
    try:
        connection.run_async(lambda driver: driver.execute("SELECT 1", timeout=5))
    except (
        asyncpg.PostgresConnectionError,
        asyncpg.InterfaceError,
        asyncpg.CannotConnectNowError,
        OSError,
    ) as exc:
        raise DisconnectionError("Stale PostgreSQL connection") from exc


if database_url.startswith("postgresql+asyncpg:"):
    event.listen(engine.sync_engine, "checkout", ping_postgres)

    @event.listens_for(engine.sync_engine, "checkin")
    def remember_checkin(connection, record):
        if connection is not None:
            record.info["checked_in"] = monotonic()


AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncIterator[AsyncSession]:
    """Provide a transactional async database session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def init_db() -> None:
    """Keep legacy auth bootstrap. Alembic owns the conversation schema."""
    from app.auth.models import User

    async with engine.begin() as conn:
        await conn.run_sync(cast(Table, User.__table__).create, checkfirst=True)


async def close_db() -> None:
    """Dispose database connection pool on shutdown."""
    await engine.dispose()
