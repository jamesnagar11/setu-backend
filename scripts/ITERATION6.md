# Iteration 6 verification

Use the existing Setu backend and frontend checkouts. Apply the existing migrations to your development database. The live workflow uses the same provider, classifier, retrieval models and matching corpus indexes as the backend workflow CLI. Remote generation and classification use the configured services and can consume credits. With a local provider use a model with streaming support.

Start the backend from its root with the following command. Configure CORS_ORIGINS to include the frontend origin.

~~~powershell
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

In setu-frontend use NEXT_PUBLIC_SETU_MODE=live and NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 in .env.local. Start npm run dev and open http://localhost:3000/chat. Sign in before submitting. Demo mode is explicitly isolated and has sample answers.

1. Create a conversation by sending the first question. Watch text arrive. Open a citation and check the year and scope.
2. Start dictation, speak, stop recording and edit the draft. Check that nothing was submitted until Send.
3. Use hands-free mode. Ask one question and pause. Keep the pending answer visible through the final transcript. Try Stop answer or speak again. No speech synthesis runs in live mode.
4. Refresh and reopen the conversation in History. Create another and switch between them. Load earlier pages for long histories. Sign out and check that the transcript disappears.
5. Retry with no speech model configured. Typed chat should still work. Disconnect network during an answer, restore it and compare the UI to the messages endpoint. The server interrupts a disconnected run. An accepted request can be recovered through history. A question that never reached the server may need to be submitted again.

## Event contract

Socket.IO polling reuses the authenticated control connection. Binary audio remains on audio. Dictation and interim speech remain on assistant. An ag-ui envelope contains v, chatId, requestId, turnId, runId, messageId, seq and an event following https://docs.ag-ui.com/concepts/events. The request ID is the UI typed request or speech segment key. The turn ID comes from the database. Message IDs are stream-scoped. History uses persisted IDs and merges by turn ID. CUSTOM carries progress, sources and cancellation. Tool activity exposes a redacted argument object and completion status. Session identity comes from the authenticated socket and every chat access checks ownership. A single process owns each connection. Multi-worker coordination is deferred to iteration 9.

## Checks

Run uv run python -m pytest tests -q and uv run python scripts/test_chats_postgres.py in the backend. The latter uses Docker. In the frontend run npm ci, npm run lint, npx tsc --noEmit, npm run build, then npm run start -- -p 3417. In a second terminal run npx playwright install chromium and node scripts/chat-browser.cjs. The Playwright harness assumes the above live API base URL, stubs REST and uses a local Socket.IO fixture with a simulated device. The backend polling tests exercise the actual graph and persistence using fixture inference.
