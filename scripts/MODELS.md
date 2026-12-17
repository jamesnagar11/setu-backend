# Setu model setup

From the backend root run `uv sync --frozen` then `uv run --no-sync python scripts/download_models.py`. This checks SHA-256 for E5, Hinglish Swift and Silero VAD under models/. The script downloads only missing or mismatched files. Use --check for offline validation, or --embeddings-only on a retrieval-only server. The models directory stays out of Git. The alternate Vosk model and optional ingestion tools are separate.

For multiple questions in the same process run `uv run python scripts/retriever_check.py -i`. Type /quit to finish. The 199/199 progress indicator is local weight loading. A new Python process loads its own copy.

## Render example

Use the backend root and Python 3.12 with uv. Keep the normal database, JWT and Qdrant environment settings in the service configuration.

Build command

```sh
uv sync --frozen --no-dev && uv run --no-sync python scripts/download_models.py
```

Start command

```sh
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT"
```

Set these runtime environment variables to enable the current voice model and warm the retriever during FastAPI startup.

```dotenv
VOICE_ENGINE=hinglish-swift
VOICE_MODEL_PATH=models/hi-hinglish-swift
VOICE_VAD_PATH=models/silero_vad.onnx
PRELOAD_RETRIEVER=true
```

When preloading is enabled, handlers can use `await request.app.state.retriever.retrieve(question)`. The Qdrant collection must be reachable during startup. No retrieval endpoint is added. Leave PRELOAD_RETRIEVER unset for voice-only use.

A clean build downloads the files again if the build environment has no cached copies. Keep models/ in the deployed build output. Each worker loads its own model into memory at startup, so start with one worker and check available RAM. The interactive CLI is a separate process.

