# Setu engineering progress

## 1 of 11 · Chat storage — manually verified

Implemented in the backend. No frontend or agent integration yet. Run the database migration before using the Chats API. See [verification guide](scripts/CHAT.md).

- Account ownership comes from the active bearer token. A chat has many interaction sessions and turns. Chat-level row locks serialize message numbering and request deduplication on PostgreSQL.
- Use one short-lived AsyncSession per operation. Call start_session, accept_turn, start_turn, record_tool as needed, finish_turn and end_session from app.chat.service. Only a successful start_turn claim may launch generation. Finish writes answer and citations atomically. Failed and interrupted turns retain their status.
- Public history is for display. Iteration 2 reads internal messages and joins the tool records by request/result message IDs for context. Keep those records private.
- Docker PostgreSQL checks cover fresh and existing accounts, duplicate submissions and pagination. The normal test suite skips the PostgreSQL-only race test. No migration has been applied to the configured application database.

## 2 of 11 · Conversation memory — manually verified

See [memory verification](scripts/MEMORY.md). Apply 0002_memory before using memory. The application database was left unchanged. The private MemoryService.prepare interface accepts an unsaved question or an existing turn ID and returns a bounded prompt, retrieval query and allocation report.

- Summaries are versioned, incremental and protected against stale writers. The optional worker defaults off during preview testing. The inspection CLI can explicitly save or rebuild previews.
- Iteration 3 injects the real summarizer and provider counter into FastAPI. Preview excerpts are only test data. Topic resolution uses heuristics. No live voice or frontend integration yet.

## 3 of 11 · Generic LLM providers — manually verified

Run [provider verification](scripts/LLM.md). FastAPI owns app.state.llm and uses it for opt-in rolling summaries. The independent CLI tests providers without database writes. No migration or new package required. The existing inspection CLI still generates previews.

- The local default is Ollama qwen3:1.7b on CPU. GPU trials timed out. The installed 4B template forced thinking. The 1.7B CPU benchmark with no other loaded Ollama model produced first text in 5.266 s (cold English), 0.687 s (warm Hindi), 0.511 s (warm Hinglish). Single samples only. Hinglish quality was weak. Local cancellation, client reuse and summary generation succeeded.
- OpenAI and OpenRouter tested with mock streams only. No paid calls. No tools executed. The next workflow should handle incomplete streams, validate citations and close the stream on early exits.

## 4 of 11 - Intent-aware LangGraph workflow, awaiting manual review

[Verification and migration guide](scripts/WORKFLOW.md). The approved migration was applied to the configured PostgreSQL database. Alembic confirmed 0003_workflow_context at head with no pending changes. This additive migration stores clarification status, linked user sequences, intent and evidence counts on each completed turn. It does not require rebuilding the corpus.

- Local query resolution makes no provider calls. The TypeSafe Jev classifier runs concurrently with a search subgraph. Fuse up to 20 dense and BM25 candidates, rerank to 12, then choose a policy for eight intents. Score and expand only the selected anchors with the original query embedding. Keep whole anchors and fit whole supports to adaptive budgets.
- The generation model can ask at most three successive clarifications. It can invoke at most two tools per turn, including a bounded campus document reader for document, procedure and multi-hop requests. Ingested text may be used when fresh extraction fails.
- Five synthetic Jev checks used the authorized credits. List, document, comparison, temporal and procedure matched the intended labels (confidence 0.98 to 1.00). This small sample cannot establish accuracy. Four classifier plus retrieval CLI runs took 4.744 s (first document), 2.413 s (comparison), 1.131 s (temporal) and 1.681 s (procedure) after opening the retriever. The extra join wait was 0 to 1 ms. Reranking alone took 0.606 to 3.168 s. These measurements exclude generation.
- Retrieved candidates still included unrelated pages, particularly for ambiguous dates and comparisons. The scanned hostel form had no directly extractable PDF text. The matching indexed copy yielded 4,113 characters. Check scope and effective dates manually. Citation validation does not prove applicability or entailment.
- The full offline suite passed 129 tests with 3 skipped. Docker PostgreSQL passed 47 tests with one opt-in skip on each fresh and legacy database. Ruff and targeted mypy passed. No frontend, Socket.IO, corrective retrieval, TTS or ingestion changes in this revision.

The final local Qwen3 1.7B CPU smoke test replayed the list decision without another paid request. With live retrieval and disposable chat storage the model acknowledged the missing recruiter names after 42 seconds. Voice latency remains unresolved.

OpenRouter verification · The decoder accepts an empty usage trailer that repeats the final choice, including after tool calls. Later content, tool calls and conflicting finish reasons remain invalid. The workflow exposes safe provider error codes. See [timing instructions](scripts/WORKFLOW.md#comparing-generation-latency). A live openrouter/free run using synthetic evidence and disposable memory returned the expected answer with one citation in 1.862 s. Other attempts returned HTTP 400 and 429. These results exclude live search and Jev and do not establish campus latency. Offline tests passed 143 with 3 skipped. Docker PostgreSQL passed 59 tests with 1 skipped on each fresh and legacy database.

Iteration 4 tool-call follow-up · List, fact and comparison answers use retrieved evidence directly. Invalid tool batches are rejected before execution. One answer-only generation can recover before visible output, retaining completed tool results and skipping repeat retrieval. The workflow CLI reports per-stage time, intent and generation modes. Offline tests passed 155 with 3 skipped. Docker PostgreSQL passed 71 tests with 1 skipped on each fresh and legacy database. Ruff and targeted mypy passed. The live free-router turn still needs a manual retest with a rotated key.

### Iteration 4 checkpoint · ingestion and retrieval ready for manual review

[Retrieval audit, benchmark scope and publishing instructions](scripts/RETRIEVAL_AUDIT.md). The new local bm25_v2.sqlite is built for the existing 26,021 points. Rebuild both local indexes after changing or moving the catalog. No new dependencies or migrations. No Qdrant writes, full ingestion, frontend changes or provider calls in this review.

- Implemented parser and chunker v4, structure-aware grouping, passage roles, linked gap reporting, compact verified Qdrant payloads, bounded reranking, intent-aware support scores and weak-match handling. The workflow keeps up to three weak matches for diagnosis and sends no weak-only evidence for citation.
- The 13-source experiment found the annotated passage in the top five for 7/12 published, 9/12 fixed and 10/12 revised cases. The previous warm raw retrieval median was 3.205 seconds, versus 1.166 seconds after search optimization on the same 8 probes before the final support filter.
- Docker PostgreSQL 16 plus real Qdrant, replayed intent and intercepted generation. All 27 warm pre-generation requests took under 2 seconds. Median 1,047 ms, p95 1,346 ms, maximum 1,379 ms. The annotated passage was in the first five in 12/12 development and 6/6 additional cases. All three synthetic negative controls returned no citable evidence. Three recruiter list phrasings returned only weak diagnostics. The placement site is missing from the snapshot. Some role-related results are still inconclusive.
- Regression results were 167 passed, 3 skipped. Fresh and legacy Docker PostgreSQL checks each passed 72 with one opt-in skip. The existing 14 C408 and 4 BLE001 lint findings in ingestion remain.
- Later verification used live Jev, remote PostgreSQL, Qdrant and pinned OpenRouter. Five turns finished, median 1855 ms before model generation and 3/5 within two seconds. One incorrect source association motivated a follow-up citation guard. See [measurements and chunking comparison](scripts/RETRIEVAL_AUDIT.md) and [reproduction](scripts/WORKFLOW.md). The new compact-v5 profile is opt-in. No full re-ingestion or default collection change. Iteration 4 remains open.
- Final checks after the citation guard passed 184 tests with 3 skips. Fresh and legacy Docker PostgreSQL 16 each passed 84 with 1 skip. Ruff passed on 27 touched files and targeted mypy passed on 48 modules under its default checking mode.

~~~powershell
uv run python scripts/ingestion_experiment.py
uv run python scripts/benchmark_evidence.py --postgres
uv run python scripts/hybrid_check.py --intent list_retrieval "Which companies recruit students from IIIT Bhagalpur?" "What branches are available at the college?"
uv run python -m pytest tests -q
uv run python scripts/test_chats_postgres.py
~~~

Wait for approval before Iteration 5. Later stages cover the broader tool harness and guardrails, AG-UI and Socket.IO, interruption, evaluation, distributed persistence, TTS and advanced RAG.

## Iteration 4 · Parser revision under evaluation

See [parser audit](scripts/PARSER_AUDIT.md) for the isolated structured-v6 profile, multilingual comparison and remote latency samples. No full rebuild or serving-profile change. The under-two-second target is still open. Verify a staged corpus before promotion.

## Iteration 4 · Multilingual pilot and latency

The [pilot report](scripts/V6_PILOT.md) includes the five failure diagnoses, 60 new fixed-window comparisons, the Jev/OpenRouter results, and a paired verification of speculative support reads. The opt-in pilot-v6 collection has 968 points from 31 sources. Existing production collections are untouched. Build BM25 again for phonetic lookup on a matching acknowledged corpus. Keep iteration 4 open pending wider evidence and live latency verification. No full rebuild or provider switch.

Iteration 4 • Opt-in structured-v7 implemented and compared offline on 75 new questions. See scripts/V7_AUDIT.md. No live publication or profile switch. Blind release testing, acquisition and end-to-end latency verification remain open.

Iteration 4 • Retrieval revision. All original 11 misses recovered with one new miss (74/75). Frozen holdout 41/48, empty selection on 7/9 negatives. Real E5 and temporary local Qdrant validated on 25 cached documents. Local tests 146 passed, one skipped. Docker PostgreSQL fresh and legacy 85 passed, one skipped each. No live publication. See scripts/ITERATION4_VALIDATION.md for latency, release limits and commands.

## Iteration 6 - Browser workflow and persistent conversations

See scripts/ITERATION6.md. The authenticated socket delivers versioned AG-UI payloads for typed and hands-free turns. History uses owner-scoped REST endpoints. The web client retains pending turns, ignores duplicate deltas and recovers stored messages on refresh or disconnect. The production browser was checked with a local API and Socket.IO, temporary SQLite and scripted LangGraph inference. Fake browser audio verified dictation and hands-free UI transitions. Live campus answer quality, physical microphone quality and paid providers need manual validation. Keep iteration 7 on hold pending review.
