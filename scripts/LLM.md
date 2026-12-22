# Iteration 3 — provider verification

Run from the backend root. FastAPI, Qdrant and a running database are unnecessary for the independent CLI. The existing project settings still require DATABASE_URL. No new dependencies or migration are required.

## Local PowerShell

```powershell
ollama list
# Only if missing
ollama pull qwen3:1.7b
uv run python scripts/llm_check.py --benchmark
uv run python scripts/llm_check.py
```

Start Ollama first if it is offline. Each prompt is independent. Expect streaming text followed by the finish reason, seconds to first visible text, total seconds and token usage when reported. Use /quit to exit. A length finish indicates truncation. Test cancellation and recovery with these commands.

```powershell
uv run python scripts/llm_check.py --question "Write a very long essay about campus life" --cancel-after 0.5
uv run python scripts/llm_check.py --question "Say hello in one word."
uv run python -m pytest tests/test_providers.py tests/test_memory.py -q
$env:SETU_TEST_OLLAMA="1"
uv run python -m pytest tests/test_providers.py -q
Remove-Item Env:SETU_TEST_OLLAMA
uv run python scripts/test_chats_postgres.py
```

The timed command should show Cancelled if still running. Tests also check cancellation after output and reuse of a single connection pool. The live test is opt-in and pins localhost. The Docker script uses disposable PostgreSQL and includes a provider-backed summary test with a mock transport. A broken regeneration must leave the saved version intact.

## Configuration and privacy

Defaults can be overridden in the backend environment. Use an explicit model for the selected provider.

```dotenv
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:1.7b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CPU_ONLY=true
LLM_TEMPERATURE=0.2
LLM_MAX_OUTPUT_TOKENS=512
LLM_TIMEOUT_SECONDS=120
LLM_CONCURRENCY=2
LLM_RETRIES=2
LLM_TOOLS=true
MEMORY_SUMMARY_WORKER=false
```

OLLAMA_CPU_ONLY requests zero GPU layers. Set false to let Ollama choose. The installed qwen3:4b template forced an open thinking tag. Setu rejects this specific pattern. A temporary 4B template variant was also unreliable. On this machine the 1.7B CPU model completed the three sample prompts alone. Hinglish wording and instruction following need improvement. These are development settings.

For OpenAI use LLM_PROVIDER=openai and OPENAI_API_KEY. For OpenRouter use LLM_PROVIDER=openrouter and OPENROUTER_API_KEY. Set LLM_MODEL to a chat-completions model ID for that service. Store credentials only in local environment settings. Remote CLI requests require --allow-remote and may cost money. No automatic cross-provider fallback occurs. Ollama capability metadata is cached per provider. Remote models vary in feature support. Unsupported options or tools can return a provider error. Remote requests are simulated in tests.

FastAPI owns one asynchronous provider per process at app.state.llm and injects it into app.state.memory. The existing summary worker remains off by default. Enabling it processes eligible chats across the database and sends history to the configured provider. Only enable it on a suitable test database after checking the destination. Existing preview summaries remain in place until regenerated or incrementally updated. scripts/inspect_memory.py --summarize and --regenerate remain deterministic preview operations. Use separate sample chats for preview testing.

## Agent integration contract

Implement Provider in app/agent/providers/base.py for future adapters. Provide a conservative Counter or model-specific tokenizer, stream normalized events and close pooled resources via aclose. Update the provider setting and factory when registering a new adapter. No SDK-specific objects should enter the workflow.

- Convert each private memory row via Message.model_validate. Pass validated Tool definitions explicitly. Tool requests only become events after terminal validation. This layer executes no tools.
- Consume Text.delta, ToolCall and Finished events. Check Finished.reason and optional usage. Only complete stop responses are valid summaries. A failure after visible output must be recorded as an incomplete turn by the future workflow.
- Cancel the consuming task during an active request. When breaking out of iteration early, explicitly close the async generator with contextlib.aclosing. Client cancellation closes the HTTP response. Provider-side compute shutdown depends on the upstream service.
- One deadline covers queueing, requests and retry delays. Retriable transport failures and selected HTTP statuses are retried only before output. Truncated and malformed streams fail closed. Structured reasoning and recognized tagged reasoning are excluded. A model emitting unmarked reasoning as ordinary text cannot be detected reliably.
- Wire-format UTF-8 sizes plus framing are conservative estimates. Usage returned by the provider is reported separately. Keep LLM_MAX_OUTPUT_TOKENS within MEMORY_OUTPUT_RESERVE.

Protocols used here include [Ollama chat](https://docs.ollama.com/api/chat), [OpenAI streaming](https://platform.openai.com/docs/api-reference/chat-streaming) and [OpenRouter streaming](https://openrouter.ai/docs/api/reference/streaming). Provider HTTP streams are internal to the backend. No changes to browser transport were made.
