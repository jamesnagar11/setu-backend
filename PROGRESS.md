# Setu engineering progress

## 1 of 11 · Chat storage — manually verified

Implemented in the backend. No frontend or agent integration yet. Run the database migration before using the Chats API. See [verification guide](scripts/CHAT.md).

- Account ownership comes from the active bearer token. A chat has many interaction sessions and turns. Chat-level row locks serialize message numbering and request deduplication on PostgreSQL.
- Use one short-lived AsyncSession per operation. Call start_session, accept_turn, start_turn, record_tool as needed, finish_turn and end_session from app.chat.service. Only a successful start_turn claim may launch generation. Finish writes answer and citations atomically. Failed and interrupted turns retain their status.
- Public history is for display. Iteration 2 reads internal messages and joins the tool records by request/result message IDs for context. Keep those records private.
- Docker PostgreSQL checks cover fresh and existing accounts, duplicate submissions and pagination. The normal test suite skips the PostgreSQL-only race test. No migration has been applied to the configured application database.

## 2 of 11 · Conversation memory — awaiting manual review

See [memory verification](scripts/MEMORY.md). Apply 0002_memory before using memory. The application database was left unchanged. The private MemoryService.prepare interface accepts an unsaved question or an existing turn ID and returns a bounded prompt, retrieval query and allocation report.

- Summaries are versioned, incremental and protected against stale writers. The optional worker defaults off during preview testing. The inspection CLI can explicitly save or rebuild previews.
- Iteration 3 injects the real summarizer and provider counter into FastAPI. Preview excerpts are only test data. Topic resolution uses heuristics. No live voice or frontend integration yet.

## 3 of 11 � Generic LLM providers � awaiting manual review

Run [provider verification](scripts/LLM.md). FastAPI owns app.state.llm and uses it for opt-in rolling summaries. The independent CLI tests providers without database writes. No migration or new package required. The existing inspection CLI still generates previews.

- The local default is Ollama qwen3:1.7b on CPU. GPU trials timed out. The installed 4B template forced thinking. The 1.7B CPU benchmark with no other loaded Ollama model produced first text in 5.266 s (cold English), 0.687 s (warm Hindi), 0.511 s (warm Hinglish). Single samples only. Hinglish quality was weak. Local cancellation, client reuse and summary generation succeeded.
- OpenAI and OpenRouter tested with mock streams only. No paid calls. No tools executed. The next workflow should handle incomplete streams, validate citations and close the stream on early exits.

Next after approval: 4 LangGraph and RAG, 5 tools, 6 AG-UI and Socket.IO, 7 interruption, 8 evaluation, 9 distributed persistence, 10 TTS, 11 advanced RAG and deployment.
