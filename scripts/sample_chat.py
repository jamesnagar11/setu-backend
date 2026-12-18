"""Create one clearly labelled sample chat for a verified account."""

import asyncio
import sys
from getpass import getpass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.auth.service import authenticate_user
from app.chat import service
from app.chat.models import TurnStatus
from app.core.exceptions import AuthenticationError, ForbiddenError
from app.db.session import AsyncSessionLocal, close_db


async def main():
    try:
        for attempt in range(3):
            email = input("Existing Setu account email (Enter to quit): ").strip()
            if not email:
                return
            password = getpass("Setu password (typing is hidden): ")
            try:
                async with AsyncSessionLocal() as db:
                    user = await authenticate_user(db, email, password)
                break
            except AuthenticationError:
                print(
                    "Invalid email or password. For a new account, use "
                    "POST /api/v1/auth/signup in /docs on the same database, "
                    "then try again.",
                    file=sys.stderr,
                )
                if attempt == 2:
                    raise SystemExit(1) from None
            except ForbiddenError:
                raise SystemExit("This account is inactive.") from None

        async with AsyncSessionLocal() as db:
            chat = await service.create(db, user.id, "[Sample] 100 messages")
            print("Sample chat ID:", chat.id, flush=True)
            session = await service.start_session(db, user.id, chat.id)
            for i in range(1, 51):
                turn, _ = await service.accept_turn(
                    db, user.id, chat.id, session.id, str(i), f"Sample question {i}"
                )
                await service.start_turn(db, user.id, chat.id, turn.id)
                await service.finish_turn(
                    db,
                    user.id,
                    chat.id,
                    turn.id,
                    TurnStatus.completed,
                    f"Sample answer {i}",
                )
            _, created = await service.accept_turn(
                db, user.id, chat.id, session.id, "50", "Sample question 50"
            )
            if created:
                raise RuntimeError("Duplicate request created another turn")
            await service.end_session(db, user.id, chat.id, session.id)
            print("Saved 50 turns. Replaying request 50 created no duplicate.")
    finally:
        await close_db()


if __name__ == "__main__":
    asyncio.run(main())
