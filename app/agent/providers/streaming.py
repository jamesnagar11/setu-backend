"""Decode Ollama NDJSON and Chat Completions SSE into the same stream."""

import json
import re
from collections.abc import AsyncIterator
from uuid import uuid4

from .base import (
    Event,
    Finished,
    ProviderError,
    Text,
    ToolCall,
    ToolRequestError,
    Usage,
)


class Visible:
    """Hold possible split tag prefixes. Never publish a hidden reasoning span."""

    tag = re.compile(r"</?(?:think|thinking|reasoning)>", re.IGNORECASE)

    def __init__(self):
        self.tail = ""
        self.hidden = False

    def feed(self, text: str) -> str:
        text = self.tail + text
        self.tail = ""
        out = ""
        while match := self.tag.search(text):
            if not self.hidden:
                out += text[: match.start()]
            self.hidden = not match.group().startswith("</")
            text = text[match.end() :]
        i = text.rfind("<")
        if (
            i >= 0
            and len(text) - i < 14
            and any(
                tag.startswith(text[i:].lower())
                for tag in (
                    "<think>",
                    "</think>",
                    "<thinking>",
                    "</thinking>",
                    "<reasoning>",
                    "</reasoning>",
                )
            )
        ):
            self.tail = text[i:]
            text = text[:i]
        return out + ("" if self.hidden else text)


async def frames(lines: AsyncIterator[str], native: bool) -> AsyncIterator[str]:
    data: list[str] = []
    size = 0
    async for line in lines:
        if len(line) > 1048576:
            raise ProviderError("Oversized stream frame")
        if native:
            if line.strip():
                yield line
        elif not line:
            if data:
                yield "\n".join(data)
                data = []
                size = 0
        elif line.startswith("data:"):
            size += len(line)
            if size > 1048576:
                raise ProviderError("Oversized stream frame")
            data.append(line[5:].lstrip())
    if data:
        yield "\n".join(data)


def usage_of(data: dict, native: bool) -> Usage | None:
    a, b = (
        ("prompt_eval_count", "eval_count")
        if native
        else ("prompt_tokens", "completion_tokens")
    )
    values = (data.get(a), data.get(b))
    if any(x is not None and (type(x) != int or x < 0) for x in values):
        raise ProviderError("Invalid usage")
    return Usage(*values) if values != (None, None) else None


async def decode(
    lines: AsyncIterator[str], native: bool, allowed: set[str]
) -> AsyncIterator[Event]:
    visible = Visible()
    emitted = False
    reason = None
    usage = None
    parts: dict[int, dict] = {}
    done = False
    size = 0
    async for raw in frames(lines, native):
        if not native and raw.strip() == "[DONE]":
            done = True
            break
        packet = json.loads(raw)
        if "error" in packet:
            raise ProviderError("Provider reported a stream error")
        if native:
            delta = packet["message"]
            if packet.get("done") is True:
                reason = packet.get("done_reason") or "stop"
                usage = usage_of(packet, True)
                done = True
        else:
            if packet.get("usage"):
                usage = usage_of(packet["usage"], False) or usage
            choices = packet["choices"]
            if not choices:
                continue
            choice = choices[0]
            if choice.get("index", 0) != 0 or len(choices) != 1:
                raise ProviderError("Unexpected stream choice")
            delta = choice["delta"]
            if reason is not None:
                # OpenRouter can repeat the final choice in its usage trailer.
                # Accept only accounting metadata, never more output or a new outcome.
                if (
                    packet.get("usage")
                    and choice.get("finish_reason") in (None, reason)
                    and delta.get("role") in (None, "assistant")
                    and not any(value for key, value in delta.items() if key != "role")
                ):
                    continue
                raise ProviderError("Unexpected stream choice")
            reason = choice.get("finish_reason")
        text = visible.feed(delta.get("content") or "")
        if text:
            emitted = True
            yield Text(text)
        for fragment in delta.get("tool_calls") or []:
            if not isinstance(fragment, dict) or not isinstance(
                fragment.get("function", {}), dict
            ):
                raise ToolRequestError("Malformed tool request")
            fn = fragment.get("function", {})
            idx = len(parts) if native else fragment.get("index")
            if type(idx) != int or not 0 <= idx < 16:
                raise ToolRequestError("Invalid tool index")
            if native:
                parts[idx] = {
                    "id": fragment.get("id") or uuid4().hex,
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments"),
                }
            else:
                part = parts.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                for key, value in (
                    ("id", fragment.get("id")),
                    ("name", fn.get("name")),
                    ("arguments", fn.get("arguments")),
                ):
                    if value is not None:
                        if not isinstance(value, str):
                            raise ToolRequestError("Malformed tool request")
                        size += len(value)
                        if size > 65536:
                            raise ToolRequestError("Tool arguments too large")
                        part[key] += value
        if done:
            break
    if not done or reason not in ("stop", "tool_calls", "length"):
        raise ProviderError("Incomplete or rejected stream")
    if visible.tail and not visible.hidden:
        emitted = True
        yield Text(visible.tail)
    if reason == "length" and (parts or not emitted):
        raise ProviderError("Output token limit reached")
    if parts:
        if not native and reason != "tool_calls":
            raise ToolRequestError("Incomplete tool request")
        calls: list[ToolCall] = []
        for idx in range(len(parts)):
            if idx not in parts:
                raise ToolRequestError("Invalid tool index")
            part = parts[idx]
            try:
                if not native:
                    part["arguments"] = json.loads(part["arguments"])
                call = ToolCall.model_validate(part)
            except (TypeError, ValueError, RecursionError):
                raise ToolRequestError("Malformed tool request") from None
            if call.name not in allowed:
                raise ToolRequestError("Unsupported tool")
            if any(c.id == call.id for c in calls):
                raise ToolRequestError("Duplicate tool request")
            calls.append(call)
        for call in calls:
            yield call
        yield Finished("tool_calls", usage)
    elif reason == "tool_calls":
        raise ToolRequestError("Incomplete tool request")
    elif not emitted:
        raise ProviderError("Empty provider response")
    else:
        yield Finished("length" if reason == "length" else "stop", usage)
