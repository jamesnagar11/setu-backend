# Iteration 4 · Verify grounded conversations

Run from the backend root. The CLI uses PostgreSQL, local E5 and mMARCO, Qdrant, the SQLite indexes and the configured generation provider. Existing databases require the additive 0003_workflow_context migration. Confirm DATABASE_URL points to your intended development database before upgrading. No re-ingestion is needed.

```powershell
uv sync --locked
uv run alembic current
uv run alembic upgrade head
uv run alembic current
```

## Privacy and configuration

In the ignored .env file, TYPESAFE_API_KEY enables TypeSafe Jev. The default TYPESAFE_MODEL is jev-latest. Every new workflow turn with a key and INTENT_ENABLED=true can spend credits on one request to api.typesafe.ai. The request includes up to 1,600 characters of the current utterance and three recent completed user messages (320 characters each), plus associated clarification questions (180 each). If the last response failed, only its student question is eligible as earlier context. With history, the same request also asks whether the utterance depends on that history. Only confident decisions (at least 0.85 and the configured minimum) can override local linking. This affects evidence selection and generation at the join. It cannot recover a document missed by both parallel searches. It excludes account identifiers, credentials, other answers, tools, summaries and retrieved evidence. These messages may contain personal data. Setting INTENT_ENABLED=false disables this transfer. SEARCH_RESOLVE_HISTORY=false disables both local history selection and classifier history. The ordinary backend test suite uses mocks.

## Measuring real pre-generation time

Use a new OpenRouter key in the ignored .env. The following settings are scoped to the current PowerShell session. Confirm the selected free model is still available and supports disabling reasoning. For a model that requires reasoning, leave OPENROUTER_REASONING_EFFORT at default. [OpenRouter documents](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) that hiding reasoning still consumes output tokens. The [free router](https://openrouter.ai/docs/guides/routing/routers/free-router) may choose a different model on every turn.

~~~powershell
$env:LLM_PROVIDER = "openrouter"
$env:LLM_MODEL = "nvidia/nemotron-3.5-lightning:free"
$env:OPENROUTER_REASONING_EFFORT = "none"
uv run python scripts/live_workflow_probe.py --remote-db --live
~~~

This creates a temporary random schema on the configured PostgreSQL database with a synthetic account. It requires permission to create a schema. Cleanup removes only the benchmark tables and schema. Qdrant is read-only. One separate warmup uses a stub answer and no classifier. The next five questions run in a new chat. This sequence includes Hindi and Hinglish follow-ups and a topic switch. With --live it sends campus passages to OpenRouter and up to five paid Jev requests. Add --limit 1 for a single paid question. Use --generation-only instead of --live for free generation without Jev. Omitting both measures the database and retriever with a stub answer and different control phrasings.

The per-case times in milliseconds start when the final text enters Workflow.run. The before field stops at entry to the first model stream. The first field measures raw text, visible measures text released by the citation checks, and total includes durable finalization. Count errors separately. A pre-generation pass does not imply a completed answer. The excerpt flag only checks for annotated strings in the prompt. Review actual claims and citations independently.

To test your own account with real history, run the following. This saves real turns and may use provider credits.

~~~powershell
uv run python scripts/workflow_check.py --allow-remote --timings
~~~

## One-time setup

Run in the backend root. The current checkout already has the model files and both indexes. Check the hashes offline with `uv run python scripts/download_models.py --workflow-only --check`. For another machine, prepare the existing E5 model, copy the matching live ingestion catalog and run the following. The structural index records the local catalog path. Rebuild both indexes after publishing or moving the catalog. Restart the process to refresh the Qdrant collection count.

```powershell
uv run python scripts/download_models.py --workflow-only
uv run python scripts/build_context_index.py data/ingestion-fresh/live/catalog.sqlite
uv run python scripts/build_bm25.py
```

These commands do not publish or delete Qdrant points. A missing or outdated lexical index returns rebuild_bm25_index. A failed structural lookup can fall back to Qdrant.

## Inspect retrieval without saving a chat

See [the retrieval audit](RETRIEVAL_AUDIT.md) for the chunking experiment, the isolated Docker benchmark and guidance on distinguishing a missing source from a slow model. The new lexical index uses data/bm25_v2.sqlite. The older index can still be read in compatibility mode, which lacks the new search roles and compact metadata. Rebuild once on each machine that has only the old index.

```powershell
uv run python scripts/hybrid_check.py "Which companies hire students through campus placements?" --intent list_retrieval --full
uv run python scripts/hybrid_check.py "Compare two admission batches" --intent comparison
# Optional paid classifier check, one request per question
uv run python scripts/hybrid_check.py "When is the registration deadline?" --classify
```

Look for per-stage times, candidate counts, anchors and related text. The counts can be smaller than the configured limits when unique evidence is unavailable. The timer starts after opening retrieval. The first reranking includes model initialization. This path skips memory and generation. Compare both questions against the source text. A generic placement statement cannot establish a list of recruiters. The older retriever_check.py still measures direct dense retrieval.

## Manual verification

```powershell
cd D:\me\setu-backend
uv run alembic current
ollama list
uv run python scripts/workflow_check.py
```

Use the same active account as in the chat tests. The password stays hidden. Each launch without --chat creates a new saved chat. Copy its ID. The first question initializes retrieval and may load the Ollama model. Each subsequent question reuses the same graph, provider and retriever in this process. The CLI uses Ollama by default. Remote provider use requires --allow-remote and may send conversation history and evidence to a billable service.

### Comparing generation latency

Run each provider in a new process and use equivalent prompts and history. Keep the first (cold) turn separate from subsequent turns. For Ollama, set LLM_PROVIDER and LLM_MODEL to the local model in .env and run `uv run python scripts/workflow_check.py --timings`. With OpenRouter configured, run the command below only if you want to share chat context and retrieved evidence with the selected service.

```powershell
uv run python scripts/workflow_check.py --allow-remote --timings
```

The timing report includes the selected intent, generation mode for each LLM call, and elapsed time per graph stage. The dense and BM25 searches can both wait for the same retriever startup. The intent classifier also runs in parallel. Do not add these stage times together. For example, compare the first and second questions in one process to see whether the initial delay comes from opening the retriever or loading the reranker.

List, factual and comparison intents use evidence directly. Temporal questions can request the clock. Document, procedure and multi-hop questions retain access to the scoped reader when enabled. Unclassified questions can still request the basic tools. When a tool-enabled generation requests an invalid batch before visible output, Setu discards the entire batch and makes one answer-only attempt with the same evidence. This can cost one additional generation request. No tool retry occurs after a visible answer. A failed turn stays in history. Ask again with a fresh request ID to create a new turn.

The first-text and visible-answer timestamps are elapsed from turn submission. **Before LLM** includes database work, model initialization, retrieval, the classifier join and prompt preparation. **First model text** is when the adapter produces its first text, while **first visible answer** waits for Setu's validation. Subtract Before LLM from first model text to isolate the wait for model text, including network and any earlier tool rounds. **LLM streams** is cumulative time spent with generation streams open, including retries and output handling. **Total** includes persistence. These measurements overlap. A missing milestone displays n/a.

The [free router](https://openrouter.ai/docs/guides/routing/routers/free-router) can choose different models across calls. For a repeatable comparison pin a single available tool-capable free model. A provider_http_429 means rate limiting. For provider_http_400 check model compatibility and provider availability. Submit again with a fresh request ID after addressing the issue. The CLI never prints upstream error bodies.

### Sample questions

Try these inputs in order.

1. **What is the full name of IIIT Bhagalpur?** Check the cited answer against the printed source. Numbers in brackets refer to the source list for that answer. The model cannot choose the URL.
2. **What are the BTech hostel fees for first year?** Check whether the response gives the applicable cohort and conditions or asks for missing details. There is no fixed year question.
3. **2022** should refer to the preceding question. Check the cited batch and amount in the original document. An uncertainty response is preferable to guessing.
4. **Does that include mess charges?** Verify the source distinguishes hostel fees from mess fees. Do not treat historical prices as current fees.
5. **Where can I find admission documents?** Check that a new topic retrieves its own sources.
6. **Who is the current placement coordinator?** Check recency and whether uncertainty is acknowledged.
7. **What is the confirmed 2099 hostel fee?** Expect uncertainty if evidence is missing. Flag any unsupported amount.
8. Enter /history to read the latest 20 saved messages. Enter /quit to close the session.

Reopen the same conversation after quitting.

```powershell
$chat = Read-Host "Saved chat UUID"
uv run python scripts/workflow_check.py --chat $chat
```

Use /history. Confirm the same answers, citations and order. A different account should get Chat not found. For an idempotency check, execute the next command twice with the same account and chat.

```powershell
uv run python scripts/workflow_check.py --chat $chat --request-id manual-check-1 --question "What is IIIT Bhagalpur?"
```

The second invocation prints Existing turn with the same ID. The prior answer remains in /history. Reusing the ID with a different question is rejected. Press Ctrl+C once during generation to interrupt and exit. Reopen with --chat and check that the interrupted request and any already delivered statements have interrupted status.

## Automated checks

```powershell
uv run python -m pytest tests/test_workflow.py -q
uv run python scripts/test_chats_postgres.py
uv run python -m pytest tests -q
```

The first command uses a temporary database by default. Leave SETU_CHAT_TEST_URL unset. The Docker script provisions fresh and existing-user PostgreSQL databases and removes its container after testing. Offline checks include CLI authentication and reopening, parallel chats, duplicate requests, explicit budget failures, source validation, partial output, stream closure, cancellation and timeouts.

Optional live smoke test with temporary chat storage and read-only retrieval from the configured Qdrant collection. This requires local Ollama, E5 and network access to Qdrant. It checks completion and prints the answers for human review. It cannot prove factual correctness.

```powershell
$env:SETU_TEST_WORKFLOW="1"
try { uv run python -m pytest tests/test_workflow.py::test_live -q -s } finally { Remove-Item Env:SETU_TEST_WORKFLOW }
```

## Integration notes

FastAPI exposes app.state.workflow. Supply an authenticated Request and await workflow.run(request, emit). The async event sink provides backpressure. A new turn emits started, then zero or more text events, then finished or error. A duplicate emits duplicate only. Each text event carries its delta and cumulative sources. Cancel the task for interruption. The runtime persists delivered partial output and propagates cancellation to the caller. It never writes individual tokens. Graceful cancellation differs from a process crash, which can leave a running turn requiring recovery.

## Execution and limits

Local query resolution uses only completed exchanges and their stored clarification status, depth and linked user sequences. Numeric replies, reference words and short clarification answers may continue a chain. Complete new questions usually start a fresh search. These are fallible language heuristics. No provider is called inside the resolver. MAX_CLARIFICATIONS defaults to 3. Repeated identical clarifications and attempts beyond the cap yield an uncertainty response.

The LangGraph search subgraph runs dense and BM25 concurrently, fuses by RRF and reranks 20 candidates down to 12 with the local multilingual cross-encoder. SEARCH_CANDIDATES, SEARCH_ANCHORS and SEARCH_RERANK configure that stage. With reranking off, the shortlist follows fusion rank. Use --full to compare raw cosine, fusion rank, cross-encoder logit and the heuristic support score. SEARCH_MIN_RELEVANCE defaults to 0.10. With reranking enabled, a weak-only result retains up to three diagnostic matches outside the citation set. Disabling reranking also disables the support check. The CLI reports turn admission and queue time separately from the wait between starting the first provider request and receiving model text. The independent classifier runs concurrently with the entire subgraph. At the join, absent credentials, malformed results, HTTP failures, a 1.5 second deadline or confidence below 0.60 select other. Adjust INTENT_TIMEOUT_SECONDS and INTENT_MIN_CONFIDENCE if needed. No paid retry is performed.

| Intent | Anchor cap | Support per anchor | Soft evidence target | Priority |
|---|---:|---:|---:|---|
| factual_lookup | 3 | 2 | 1250 | Continuations and neighbors |
| list_retrieval | 5 | 2 | 3500 | List continuations, parent and section |
| document_lookup | 5 | 2 | 2600 | Attachments, figures and parent |
| procedural | 5 | 4 | 5300 | Continuations and following steps |
| comparison | 7 | 2 | 5000 | Shared qualifiers and section diversity |
| multi_hop | 4 | 3 | 4300 | Parents, links and referrers |
| temporal | 5 | 2 | 3300 | Explicit years in text and adjacent conditions |
| other | 3 | 3 | 2600 | Balanced fallback |

These are starting budgets. SEARCH_SUPPORT caps all support counts at 4 by default. Selection can reserve a slot for a complete lexical match or diversify a single section. Only survivors expand, reusing the dense query vector. The prompt keeps all unique anchors and adds full supports in rounds up to the target. Linked clarifications add 400 tokens per level up to 800. The soft target includes metadata and can be exceeded by mandatory anchors. Skipped supports are counted in chat_turns.workflow_context. If mandatory evidence exceeds MEMORY_EVIDENCE_BUDGET (12288) or MEMORY_WINDOW (16384 with reserve), expect full_evidence_exceeds_budget. Qwen3 uses a local tokenizer estimate. Other providers fall back to conservative byte estimates.

At most two read-only tools can run per turn. Document, procedure and multi-hop requests can use read_document when the model needs a source beyond the excerpts. It accepts only a current evidence number. Live downloads are limited to HTTPS on iiitbh.ac.in and www.iiitbh.ac.in, pinned public IPs, no redirects or query strings, 4 MiB, a 6 second timeout and a separate parser process. HTML, text PDF (up to 50 pages) and DOCX are supported. On failure, a bounded matching indexed copy may be used, explicitly labelled as potentially stale. Scanned pages depend on existing ingestion OCR. Oversized documents fail explicitly and the excerpts remain available. Downloaded text is not persisted in tool history. DOCUMENT_TOOL_ENABLED=false disables this tool and LLM_TOOLS=false disables all tools. Publication time, applicable scope and actual source support still require review.

Default ceilings are 120 seconds per provider call and 160 seconds per workflow. WORKFLOW_CONCURRENCY defaults to 4. This iteration does not connect the browser or run corrective retrieval.

References include the [TypeSafe API](https://api.typesafe.ai/docs), [LangGraph execution model](https://docs.langchain.com/oss/python/langgraph/graph-api), [mMARCO model](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) and [OWASP guidance](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html).
