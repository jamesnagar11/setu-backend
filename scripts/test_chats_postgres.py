"""Exercise migrations and chat APIs in a new loopback-only Docker container."""

import os
import secrets
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


@contextmanager
def disposable_postgres():
    """Provide an isolated loopback database server for one test run."""
    password = secrets.token_hex(20)
    container = docker(
        "run",
        "--rm",
        "-d",
        "-p",
        "127.0.0.1::5432",
        "-e",
        f"POSTGRES_PASSWORD={password}",
        "postgres:16-alpine",
    )
    try:
        for _ in range(60):
            if (
                subprocess.run(
                    [
                        "docker",
                        "exec",
                        container,
                        "pg_isready",
                        "-h",
                        "127.0.0.1",
                        "-U",
                        "postgres",
                    ],
                    stdout=subprocess.DEVNULL,
                    check=False,
                ).returncode
                == 0
            ):
                break
            time.sleep(1)
        else:
            raise RuntimeError("PostgreSQL failed to start")
        port = docker("port", container, "5432/tcp").split(":")[-1]
        yield container, f"postgresql+asyncpg://postgres:{password}@127.0.0.1:{port}"
    finally:
        docker("stop", container)


def main():
    with disposable_postgres() as (container, server):
        for database in ("fresh", "legacy"):
            print(f"Checking {database} database", flush=True)
            docker("exec", container, "createdb", "-U", "postgres", database)
            url = f"{server}/{database}"
            env = dict(
                os.environ,
                DATABASE_URL=url,
                SETU_CHAT_TEST_URL=url,
                AUTO_CREATE_TABLES="false",
                ENVIRONMENT="test",
                DB_ECHO="false",
                JWT_SECRET_KEY=secrets.token_hex(32),
            )

            def run(*args, env=env):
                subprocess.run([sys.executable, *args], env=env, cwd=ROOT, check=True)

            if database == "legacy":
                run(
                    "-c",
                    """import asyncio
from app.db.session import engine
from app.auth.models import User
async def setup():
    async with engine.begin() as db:
        await db.run_sync(User.__table__.create)
        await db.execute(User.__table__.insert().values(name="Existing", email="existing@example.com",hashed_password="preserve"))
    await engine.dispose()
asyncio.run(setup())""",
                )
            run("-m", "alembic", "upgrade", "head")
            run("-m", "alembic", "check")
            if database == "legacy":
                saved = docker(
                    "exec",
                    container,
                    "psql",
                    "-U",
                    "postgres",
                    "-d",
                    database,
                    "-Atc",
                    "SELECT hashed_password FROM users WHERE email='existing@example.com'",
                )
                if saved != "preserve":
                    raise RuntimeError("Existing account changed")
            else:
                run("-m", "alembic", "downgrade", "base")
                run("-m", "alembic", "upgrade", "head")
            run(
                "-m",
                "pytest",
                "tests/test_chat.py",
                "tests/test_memory.py",
                "tests/test_workflow.py",
                "-q",
                "--tb=short",
            )


if __name__ == "__main__":
    main()
