"""Pooled HTTP adapter with explicit destination and bounded retries."""

import asyncio
import random
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx

from app.core.config import Settings, settings
from app.memory.context.budget import Counter, encode

from .base import Event, Message, ProviderError, Tool
from .streaming import decode
from .wire import messages_for, tools_for

REMOTE = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}


def wait_seconds(value: str | None, attempt: int) -> float:
    if value:
        try:
            return max(0, float(value))
        except ValueError:
            try:
                return max(
                    0,
                    (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds(),
                )
            except (ValueError, TypeError, OverflowError):
                pass
    return 0.25 * 2**attempt + random.uniform(0, 0.1)


class HTTPProvider:
    def __init__(
        self, config: Settings, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.config = config
        self.native = config.LLM_PROVIDER == "ollama"
        self.model = config.LLM_MODEL.strip()
        if (
            not self.model
            or config.LLM_MAX_OUTPUT_TOKENS > config.MEMORY_OUTPUT_RESERVE
        ):
            raise ProviderError("Check model name and memory output reserve")
        headers = {}
        if self.native:
            root = config.OLLAMA_BASE_URL.rstrip("/")
            self.url = root + "/api/chat"
            self.show = root + "/api/show"
        else:
            key = (
                config.OPENAI_API_KEY
                if config.LLM_PROVIDER == "openai"
                else config.OPENROUTER_API_KEY
            )
            if not key.get_secret_value().strip():
                raise ProviderError("Configure the selected provider API key")
            headers["Authorization"] = "Bearer " + key.get_secret_value().strip()
            self.url = REMOTE[config.LLM_PROVIDER]
        self.client = httpx.AsyncClient(
            headers=headers,
            timeout=config.LLM_TIMEOUT_SECONDS,
            transport=transport,
            limits=httpx.Limits(max_connections=config.LLM_CONCURRENCY),
            trust_env=False,
        )
        self.slots = asyncio.Semaphore(config.LLM_CONCURRENCY)
        self.lock = asyncio.Lock()
        self.capabilities: set[str] | None = None
        self.tokenizer = None
        if self.native and self.model.startswith("qwen3:"):
            from tokenizers import Tokenizer

            path = Path(__file__).resolve().parents[3] / "models/qwen3/tokenizer.json"
            if path.is_file():
                self.tokenizer = Tokenizer.from_file(str(path))
        self.counter = Counter(
            name="qwen3-estimate"
            if self.tokenizer
            else config.LLM_PROVIDER + "-wire-utf8",
            chat_template=self.count,
        )

    def count(self, rows: list[dict]) -> int:
        wire = messages_for([Message.model_validate(m) for m in rows], self.native)
        return self._wire_count(wire)

    def _wire_count(self, wire):
        if self.tokenizer:
            return (
                len(self.tokenizer.encode(encode(wire), add_special_tokens=False).ids)
                + 12 * len(wire)
                + 32
            )
        return len(encode(wire).encode()) + 8 * len(wire) + 8

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _options(self, tools: bool) -> dict:
        cfg = self.config
        if tools and not cfg.LLM_TOOLS:
            raise ProviderError("Tools disabled")
        if self.native:
            async with self.lock:
                if self.capabilities is None:
                    response = await self.client.post(
                        self.show, json={"model": self.model}
                    )
                    if response.status_code != 200:
                        raise ProviderError(
                            "Ollama model unavailable. Check ollama list"
                        )
                    info = response.json()
                    # Some Qwen templates prefill an opening tag even with think=false.
                    template = info.get("template", "")
                    suffix = template.rsplit("<|im_start|>assistant", 1)[-1].lstrip()
                    if suffix.startswith("<think>") and "</think>" not in suffix:
                        raise ProviderError(
                            "Ollama template forces reasoning. Choose a model supporting think=false."
                        )
                    self.capabilities = set(info.get("capabilities", []))
            if tools and "tools" not in self.capabilities:
                raise ProviderError("Ollama model does not advertise tools")
            options: dict = {
                "options": {
                    "temperature": cfg.LLM_TEMPERATURE,
                    "num_predict": cfg.LLM_MAX_OUTPUT_TOKENS,
                    "num_ctx": cfg.MEMORY_WINDOW,
                }
            }
            if cfg.OLLAMA_CPU_ONLY:
                options["options"]["num_gpu"] = 0
            if "thinking" in self.capabilities:
                options["think"] = False
            return options
        options = {"stream_options": {"include_usage": True}}
        if cfg.LLM_PROVIDER == "openrouter":
            reasoning: dict = {"exclude": True}
            if cfg.OPENROUTER_REASONING_EFFORT != "default":
                reasoning["effort"] = cfg.OPENROUTER_REASONING_EFFORT
            options.update(
                max_tokens=cfg.LLM_MAX_OUTPUT_TOKENS,
                temperature=cfg.LLM_TEMPERATURE,
                reasoning=reasoning,
                provider={"allow_fallbacks": False, "require_parameters": True},
            )
        else:
            options["max_completion_tokens"] = cfg.LLM_MAX_OUTPUT_TOKENS
            if not self.model.startswith(("o1", "o3", "o4", "gpt-5")):
                options["temperature"] = cfg.LLM_TEMPERATURE
        return options

    async def _run(
        self,
        messages: list[Message],
        tools: tuple[Tool, ...],
        schema: dict | None = None,
    ) -> AsyncGenerator[Event]:
        cfg = self.config
        wire = messages_for(messages, self.native)
        body: dict = {"model": self.model, "messages": wire, "stream": True}
        if tools:
            body["tools"] = tools_for(tools)
        if (
            self._wire_count(wire)
            + (len(encode(body["tools"]).encode()) if tools else 0)
            + cfg.LLM_MAX_OUTPUT_TOKENS
            > cfg.MEMORY_WINDOW
        ):
            raise ProviderError("Request exceeds configured context window")
        sent = False
        async with self.slots:
            for attempt in range(cfg.LLM_RETRIES + 1):
                try:
                    body.update(
                        await self._options(
                            bool(tools) or any(m.tool_call for m in messages)
                        )
                    )
                    if schema and self.native:
                        body["format"] = schema
                        body["options"].update(
                            temperature=0,
                            num_predict=min(cfg.LLM_MAX_OUTPUT_TOKENS, 192),
                        )
                    async with self.client.stream(
                        "POST", self.url, json=body
                    ) as response:
                        status = response.status_code
                        if status == 200:
                            async for event in decode(
                                response.aiter_lines(),
                                self.native,
                                {t.name for t in tools},
                            ):
                                sent = True
                                yield event
                            return
                        delay = wait_seconds(
                            response.headers.get("Retry-After"), attempt
                        )
                        if (
                            status not in (408, 429, 500, 502, 503, 504)
                            or attempt == cfg.LLM_RETRIES
                            or delay >= cfg.LLM_TIMEOUT_SECONDS
                        ):
                            raise ProviderError(f"Provider HTTP {status}")
                except httpx.TransportError:
                    if sent or attempt == cfg.LLM_RETRIES:
                        raise ProviderError("Provider connection failed") from None
                    delay = wait_seconds(None, attempt)
                await asyncio.sleep(delay)

    def stream_structured(
        self, messages: list[Message], schema: dict
    ) -> AsyncIterator[Event]:
        return self.stream(messages, schema=schema)

    async def stream(
        self,
        messages: list[Message],
        *,
        tools: tuple[Tool, ...] = (),
        schema: dict | None = None,
    ) -> AsyncIterator[Event]:
        deadline = asyncio.get_running_loop().time() + self.config.LLM_TIMEOUT_SECONDS
        async with aclosing(self._run(messages, tools, schema)) as events:
            while True:
                try:
                    async with asyncio.timeout_at(deadline):
                        event = await anext(events)
                except StopAsyncIteration:
                    return
                except TimeoutError:
                    raise ProviderError("Generation timed out") from None
                except (
                    httpx.HTTPError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    AttributeError,
                    RecursionError,
                ):
                    raise ProviderError(
                        "Invalid provider stream or configuration"
                    ) from None
                yield event


def create_provider(
    config: Settings = settings, *, transport: httpx.AsyncBaseTransport | None = None
) -> HTTPProvider:
    return HTTPProvider(config, transport)
