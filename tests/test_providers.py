import asyncio
import json
import os
from contextlib import asynccontextmanager

import httpx
import pytest
from pydantic import SecretStr

from app.agent.providers import (
    Finished,
    Message,
    ProviderError,
    Text,
    Tool,
    ToolCall,
    Usage,
    create_provider,
)
from app.chat.models import TurnStatus
from app.core.config import settings
from app.memory.context.history import Exchange
from app.memory.summaries.llm import LLMSummarizer

pytestmark = pytest.mark.asyncio
Q = [Message(role="user", content="Hello")]
TOOL = Tool(name="lookup", description="Find a file", parameters={"type": "object"})


def frame(delta, reason=None):
    return (
        "data: "
        + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]})
        + "\n\n"
    )


def complete():
    return (
        frame({"content": "Hi"}, "stop")
        + 'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\ndata: [DONE]\n\n'
    )


@asynccontextmanager
async def client(handler, name="openai", **options):
    config = settings.model_copy(
        update={
            "LLM_PROVIDER": name,
            "LLM_MODEL": "test",
            "OPENAI_API_KEY": SecretStr("fake-test-key"),
            "OPENROUTER_API_KEY": SecretStr("fake-test-key"),
            "LLM_RETRIES": 1,
            "LLM_CONCURRENCY": 1,
            **options,
        }
    )
    provider = create_provider(config, transport=httpx.MockTransport(handler))
    try:
        yield provider
    finally:
        await provider.aclose()


@pytest.mark.parametrize("name", ["openai", "openrouter"])
async def test_sse(name):
    def send(req):
        data = json.loads(req.content)
        assert req.url.host == (
            "openrouter.ai" if name == "openrouter" else "api.openai.com"
        )
        assert data["stream"] and req.headers["Authorization"] == "Bearer fake-test-key"
        if name == "openrouter":
            assert data["reasoning"]["exclude"]
        return httpx.Response(
            200,
            text=": ping\n\n"
            + frame({"reasoning": "private", "content": "<thi"})
            + frame({"content": "nk>secret</think>"})
            + complete(),
        )

    async with client(send, name) as p:
        assert [e async for e in p.stream(Q)] == [
            Text("Hi"),
            Finished("stop", Usage(5, 1)),
        ]


async def test_ollama_and_summary():
    seen = []

    def send(req):
        seen.append(req.url.path)
        assert "Authorization" not in req.headers
        if req.url.path == "/api/show":
            return httpx.Response(
                200, json={"capabilities": ["thinking", "completion"]}
            )
        data = json.loads(req.content)
        assert data["think"] is False
        assert "private" not in str(data)
        return httpx.Response(
            200,
            text='{"message":{"thinking":"hide","content":"Hostel"},"done":false}\n{"message":{"content":""},"done":true,"eval_count":2}\n',
        )

    async with client(send, "ollama") as p:
        assert [e async for e in p.stream(Q)] == [
            Text("Hostel"),
            Finished("stop", Usage(None, 2)),
        ]
        with pytest.raises(ProviderError, match="tools"):
            await anext(p.stream(Q, tools=(TOOL,)))
        turn = Exchange(
            1,
            "fees?",
            TurnStatus.completed,
            ({"result": "private"}, {"content": "ok"}),
            (1, 2),
        )
        model = LLMSummarizer(p, "test", 4096)
        assert await model.summarize("", [turn], p.counter, 600) == "Hostel"
        assert seen == ["/api/show", "/api/chat", "/api/chat"]


async def test_fragmented_tool_roundtrip():
    def send(req):
        data = json.loads(req.content)
        if "tools" not in data:
            assert data["messages"][-1]["tool_call_id"] == "id1"
            assert json.loads(
                data["messages"][-2]["tool_calls"][0]["function"]["arguments"]
            ) == {"a": 1}
            return httpx.Response(200, text=complete())
        a = frame(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "id1",
                        "function": {"name": "look", "arguments": '{"a":'},
                    }
                ]
            }
        )
        b = frame(
            {
                "tool_calls": [
                    {"index": 0, "function": {"name": "up", "arguments": "1}"}}
                ]
            },
            "tool_calls",
        )
        return httpx.Response(200, text=a + b + "data: [DONE]\n\n")

    async with client(send) as p:
        events = [e async for e in p.stream(Q, tools=(TOOL,))]
        assert events == [
            ToolCall(id="id1", name="lookup", arguments={"a": 1}),
            Finished("tool_calls"),
        ]
        history = Q + [
            Message(role="assistant", tool_call=events[0]),
            Message(role="tool", tool_call_id="id1", result={"ok": True}),
        ]
        reply = [e async for e in p.stream(history)]
        assert reply[0] == Text("Hi")
        with pytest.raises(ProviderError):
            await anext(p.stream(history[:-1]))


@pytest.mark.parametrize(
    "raw",
    [
        "data: {bad}\n\n",
        frame({"content": "hello"}),
        frame({}, "stop") + "data: [DONE]\n\n",
        'data: {"error":{"message":"private"}}\n\n',
        frame(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "id1",
                        "function": {"name": "lookup", "arguments": "{"},
                    }
                ]
            },
            "tool_calls",
        )
        + "data: [DONE]\n\n",
    ],
)
async def test_invalid(raw):
    async with client(lambda _: httpx.Response(200, text=raw)) as p:
        with pytest.raises(ProviderError) as err:
            _ = [e async for e in p.stream(Q, tools=(TOOL,))]
        assert "private" not in str(err.value)


async def test_retry():
    requests = []

    def send(req):
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, text=complete())

    async with client(send) as p:
        assert len([e async for e in p.stream(Q)]) == 2
        assert len(requests) == 2


async def test_secret_and_unauthorized():
    async with client(lambda _: httpx.Response(401, text="fake-test-key")) as p:
        with pytest.raises(ProviderError, match="^Provider HTTP 401$"):
            await anext(p.stream(Q))


@pytest.mark.parametrize("mode", ["cancel", "timeout", "disconnect"])
async def test_stream_cleanup(mode):
    closed = asyncio.Event()
    count = 0

    class Slow(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield frame({"content": "partial"}).encode()
            if mode == "disconnect":
                raise httpx.ReadError("private")
            await asyncio.sleep(10)

        async def aclose(self):
            closed.set()

    def send(req):
        nonlocal count
        count += 1
        return (
            httpx.Response(200, stream=Slow())
            if count == 1
            else httpx.Response(200, text=complete())
        )

    async with client(send, LLM_TIMEOUT_SECONDS=0.15) as p:
        stream = p.stream(Q)
        assert await anext(stream) == Text("partial")
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        if mode == "cancel":
            task.cancel()
        with pytest.raises(
            asyncio.CancelledError if mode == "cancel" else ProviderError
        ):
            await task
        assert closed.is_set() and count == 1
        reply = [e async for e in p.stream(Q)]
        assert reply[0] == Text("Hi")


@pytest.mark.skipif(
    os.getenv("SETU_TEST_OLLAMA") != "1", reason="Opt in to local Ollama"
)
async def test_live_local():
    cfg = settings.model_copy(
        update={"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://localhost:11434"}
    )
    provider = create_provider(cfg)
    try:
        events = [
            e
            async for e in provider.stream(
                [Message(role="user", content="Say hello in one word.")]
            )
        ]
        assert isinstance(events[0], Text) and isinstance(events[-1], Finished)
    finally:
        await provider.aclose()


async def test_forced_reasoning_template():
    def handler(request):
        assert request.url.path == "/api/show"
        return httpx.Response(
            200,
            json={
                "capabilities": ["thinking"],
                "template": "<|im_start|>assistant\n<think>\n{{ end }}",
            },
        )

    async with client(handler, "ollama") as provider:
        with pytest.raises(ProviderError, match="forces reasoning"):
            await anext(provider.stream(Q))


async def test_ollama_tool():
    def handler(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["tools"]})
        return httpx.Response(
            200,
            text=json.dumps(
                {
                    "message": {
                        "tool_calls": [
                            {"function": {"name": "lookup", "arguments": {"id": 2}}}
                        ]
                    },
                    "done": True,
                }
            )
            + "\n",
        )

    async with client(handler, "ollama") as provider:
        events = [event async for event in provider.stream(Q, tools=(TOOL,))]
        assert isinstance(events[0], ToolCall) and events[0].arguments == {"id": 2}
        assert events[1] == Finished("tool_calls")


async def test_reject_incomplete_summary():
    async with client(
        lambda _: httpx.Response(
            200, text=frame({"content": "partial"}, "length") + "data: [DONE]\n\n"
        )
    ) as provider:
        model = LLMSummarizer(provider, "test", 4096)
        with pytest.raises(ProviderError, match="Incomplete"):
            await model.summarize("previous", [], provider.counter, 600)
