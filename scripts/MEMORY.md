# Iteration 2 verification

Run these commands from the backend root in PowerShell. Docker Desktop must be running for the first command. It creates and removes an isolated PostgreSQL 16 container and exercises fresh and existing-user migrations. No application database credentials are needed for the test database.

```powershell
uv run python scripts/test_chats_postgres.py
uv run python -m pytest tests/test_memory.py -q
```

## Local application check

Confirm DATABASE_URL targets the intended development database and back it up before upgrading. Stop the development server while migrating. An Iteration 1 installation should show 0001_chats. If chat tables exist without an Alembic revision, reconcile the existing schema before upgrading. See [chat setup](CHAT.md).

```powershell
uv run alembic current
uv run alembic upgrade head
uv run alembic current
uv run python scripts/sample_chat.py --memory hostel
$chat = Read-Host "Paste sample chat UUID"
uv run python scripts/inspect_memory.py $chat --question "Is mess included?"
uv run python scripts/inspect_memory.py $chat --question "Is mess included?" --summarize
uv run python scripts/inspect_memory.py $chat --question "What about placements?"
uv run python scripts/inspect_memory.py $chat --question "Is mess included?" --regenerate
```

Use the same active Setu test account at each prompt. Text entered as a password stays hidden. The CLI output contains private conversation and tool data. Keep it local. Use synthetic questions because command arguments may remain in shell history.

- Expect 0002_memory. The sample command writes one new chat with 50 synthetic turns. It prints the ID before finishing, so wait for the success line.
- With defaults and the worker off, the first inspection shows the current question verbatim in retrieval_query and the new question once in messages. Older turns appear as an omitted range. No question is saved by inspecting.
- Saving previews should reach version 6 and history_after 83 with the default eight recent turns. The 42 older turns end with user sequence 83 and answer sequence 84. The summary contains bounded excerpts. Earlier text may drop out of this preview. All 100 original messages remain available through the Chats API.
- The preview includes available recent history regardless of topic. The workflow selects relevant turns separately. Regeneration appends a version for the same coverage. Reopen using the CLI to check persistence.
- Repeat with --memory placements and the new ID. Ask "What about last year?" and check the unmodified question and available history. Try the first ID with another account and expect Chat not found.
- Use --turn-id UUID instead of --question to inspect an already accepted turn. Repeat --evidence "sample" for independent evidence blocks. --system supplies the current instructions. No external model or retriever runs.

## Integration

FastAPI exposes app.state.memory. Call prepare with the authenticated user ID, chat ID, system instructions and exactly one of current_turn_id or an unsaved question. Supply evidence separately. Only the workflow should see the resulting private messages. Never send that object to the frontend.

The default MEMORY_WINDOW is 16384 with MEMORY_OUTPUT_RESERVE 1024. MEMORY_HISTORY_BUDGET 2400, MEMORY_SUMMARY_BUDGET 600 and MEMORY_EVIDENCE_BUDGET 12288 are caps. MEMORY_RECENT_TURNS defaults to 8. Mandatory input that cannot fit raises ValueError. Evidence blocks take priority, then summary, then recent complete exchanges. Section estimates include independent framing overhead. Use tokens.input plus tokens.output_reserve for the overall check. Counter accepts provider text or full chat-template counting callbacks. Until a tokenizer is supplied, UTF-8 bytes plus framing are a conservative estimate, not a model guarantee.

MEMORY_SUMMARY_WORKER defaults to false while the summarizer is a test double. Enable it only on a migrated test database to try automatic catch-up across all chats. Restart FastAPI after changing the setting. One task per process scans pages of eight chats, processes one batch of up to eight turns per chat, and waits ten seconds between full scans. It retries from committed coverage on restart or failure. Unfinished turns block summary advancement across that gap. Generation runs outside database transactions. Publication locks the chat and checks the prior version. No original messages are deleted.

Coverage uses the inclusive user sequence of the last whole turn. A separate upper bound on included message sequences prevents future answers from leaking into historical reads. Retrieval query resolution now lives in the workflow. Evidence is a separate preview field. The workflow requires the complete selected evidence to fit.
