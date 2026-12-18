# Iteration 1 verification

Run commands from the backend root in PowerShell with Python 3.12 and the project's uv environment.

## Disposable verification

Start Docker Desktop in Linux container mode. Run:

```powershell
uv run python scripts/test_chats_postgres.py
uv run python -m pytest tests -q
```

The first command uses the postgres:16-alpine image, a random password and a loopback-only port. It migrates a fresh database, verifies rollback and reapplication there, and adopts a separate users-only database with an existing account. Both runs should report no schema drift and four passing tests. Eight concurrent requests must create one turn. The container stops and removes itself in cleanup. The normal suite uses temporary SQLite for chat tests and skips the Docker-only concurrency case.

## Application database

Confirm DATABASE_URL points at the intended PostgreSQL database. Back it up before migration. The first revision expects an empty database or the existing Setu users schema with no chat tables. If other migrations or preexisting chat tables exist, review them first. Do not stamp a database without verifying its schema.

```powershell
uv run alembic current
uv run alembic upgrade head
uv run alembic current
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Expect revision 0001_chats. The existing users table and accounts are preserved. AUTO_CREATE_TABLES only bootstraps authentication. Run Alembic for chats. Downgrading removes chat data. For a live rollback, revert the application first and leave the additive schema in place.

## Manual checks

1. Visit http://127.0.0.1:8000/docs and use Authorize with your email as username and password. Use the signup endpoint first if needed. The default prefix below is /api/v1.
2. POST /api/v1/chats twice with {"title":"Chat A"} and {"title":"Chat B"}. Expect 201 and distinct IDs. GET /api/v1/chats?limit=1 and pass next_cursor unchanged into the Swagger cursor field for the next page. URL-encode it if constructing URLs manually.
3. PATCH /api/v1/chats/{chat_id} with {"title":"Renamed"}. GET the chat again. Extra fields such as role and user_id should return 422.
4. In a second terminal run `uv run python scripts/sample_chat.py`. Enter the same account credentials at the prompts. This intentionally creates a separate labelled sample chat with 50 question/answer pairs. A replay of request 50 must create no duplicate. The CLI uses the configured database directly. There is no public endpoint for forging assistant messages.
5. GET /api/v1/chats/{chat_id}/messages for the printed sample ID with limit 50. Expect questions 26–50 and their answers in chronological order. Pass next_cursor as cursor to obtain 1–25. Prepend older pages. The final next_cursor should be null.
6. Restart the server using the same database, authorize again and reopen the sample. Verify the same IDs, order and 100 messages. Chats A and B should still be empty.
7. Authorize as a different test user. Listing should exclude the first account's chats. Read, message history, rename and delete attempts for those IDs should return 404. Without credentials expect 401.
8. Switch back to the original account. DELETE only a disposable sample chat. Expect 204, then 404 on reopen. Deletion permanently cascades to its sessions, turns, messages, tools and citations. Other chats remain.

The frontend chat history UI is scheduled for iteration 6.
