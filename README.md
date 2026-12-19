# Setu backend

Setu is a Python and FastAPI backend for a voice assistant. It stores conversations, selects what fits in the model’s context window, and streams responses from local or hosted models. These components are being integrated. See [engineering progress](PROGRESS.md) for what has been tested end to end.

## Try the local model

You need Python 3.12+, uv and a running Ollama instance. The standalone check requires a database URL for settings validation but does not connect to a database. The example uses a placeholder in a POSIX shell.

```sh
git clone https://github.com/jamesnagar11/setu-backend.git
cd setu-backend
ollama pull qwen3:1.7b
DATABASE_URL=postgresql+asyncpg://localhost/setu_demo uv run --locked python scripts/llm_check.py --question "What is a context window?"
```

Look for streamed text, a finish reason and time to first text. To compare English, Hindi and Hinglish prompts, replace the question flag and its argument with `--benchmark`. See [provider verification](scripts/LLM.md) for cancellation and recovery checks.

## Follow a conversation through the code

1. [Chat storage](app/chat/service.py) deduplicates submissions. Only the caller that successfully claims a turn should start generation. Follow the [database guide](scripts/CHAT.md) before running migrations on a disposable PostgreSQL database.
2. [Memory preparation](app/memory/service.py) builds a bounded prompt and a retrieval query. The allocation report shows how context space was spent. [Inspect a preview](scripts/MEMORY.md) before enabling background summaries.
3. [Provider adapters](app/agent/providers) handle streaming. The [provider tests](tests/test_providers.py) cover behavior you can check without paying for hosted inference.

## Reproduce a bug

Include the command, Python version, provider, model and expected versus observed behavior. For latency issues, say whether the model was already loaded. Remove tokens, database credentials and private conversation text from logs.
