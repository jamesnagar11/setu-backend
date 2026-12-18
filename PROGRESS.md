# Setu engineering progress

## 1 of 11 · Chat storage — awaiting manual review

Implemented in the backend. No frontend or agent integration yet. Run the database migration before using the Chats API. See [verification guide](scripts/CHAT.md).

- Account ownership comes from the active bearer token. A chat has many interaction sessions and turns. Chat-level row locks serialize message numbering and request deduplication on PostgreSQL.
- Use one short-lived AsyncSession per operation. Call start_session, accept_turn, start_turn, record_tool as needed, finish_turn and end_session from app.chat.service. Only a successful start_turn claim may launch generation. Finish writes answer and citations atomically. Failed and interrupted turns retain their status.
- Public history is for display. Iteration 2 must read internal messages and join the tool records by request/result message IDs for context. Keep those records private.
- Docker PostgreSQL checks cover fresh and existing accounts, duplicate submissions and pagination. The normal test suite skips the PostgreSQL-only race test. No migration has been applied to the configured application database.

Next after approval: 2 memory, 3 providers, 4 LangGraph and RAG, 5 tools, 6 AG-UI and Socket.IO, 7 interruption, 8 evaluation, 9 distributed persistence, 10 TTS, 11 advanced RAG and deployment.
