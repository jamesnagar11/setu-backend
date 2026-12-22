"""Provider-independent messages, completed tool requests and stream events."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.memory.context.budget import Counter


class ProviderError(Exception):
    """Only expose stable diagnostics, never provider bodies or credentials."""

    @property
    def public_code(self) -> str:
        message = str(self)
        status = message.removeprefix("Provider HTTP ")
        if (
            status != message
            and len(status) == 3
            and status.isascii()
            and status.isdigit()
        ):
            return f"provider_http_{status}"
        return {
            "Generation timed out": "provider_timeout",
            "Provider connection failed": "provider_connection_failed",
            "Request exceeds configured context window": "full_evidence_exceeds_budget",
            "Output token limit reached": "provider_output_limit",
            "Empty provider response": "provider_empty_response",
            "Unexpected stream choice": "provider_unexpected_choice",
            "Incomplete or rejected stream": "provider_incomplete_stream",
            "Provider reported a stream error": "provider_stream_error",
            "Invalid provider stream or configuration": "provider_invalid_stream",
            "Unsupported tool": "provider_tool_unsupported",
            "Duplicate tool request": "provider_tool_duplicate",
            "Tool budget exceeded": "provider_tool_limit",
            "Late tool call": "provider_tool_late",
            "Malformed tool request": "provider_tool_malformed",
            "Incomplete tool request": "provider_tool_incomplete",
            "Invalid tool index": "provider_tool_malformed",
            "Tool arguments too large": "provider_tool_oversized",
        }.get(message, "provider_failed")


class ToolRequestError(ProviderError):
    """A tool batch that must be discarded before execution."""


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128)
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    arguments: dict[str, Any]


class Tool(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,128}$")
    description: str
    parameters: dict[str, Any]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "system", "assistant", "tool"]
    content: str | None = None
    tool_call: ToolCall | None = None
    tool_call_id: str | None = None
    status: str | None = None
    result: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_role(self):
        if self.role == "tool":
            if (
                not self.tool_call_id
                or self.result is None
                or self.content is not None
                or self.tool_call
            ):
                raise ValueError("Expected a linked tool result")
        elif self.tool_call_id or self.result is not None or self.status:
            raise ValueError("Unexpected tool result")
        elif self.tool_call:
            if self.role != "assistant":
                raise ValueError("Only assistants can request tools")
        elif not self.content or not self.content.strip():
            raise ValueError("Missing content")
        return self


@dataclass(frozen=True)
class Text:
    delta: str


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None


@dataclass(frozen=True)
class Finished:
    reason: Literal["stop", "length", "tool_calls"]
    usage: Usage | None = None


type Event = Text | ToolCall | Finished


class Provider(Protocol):
    counter: Counter

    def stream(
        self, messages: list[Message], *, tools: tuple[Tool, ...] = ()
    ) -> AsyncIterator[Event]: ...
    async def aclose(self) -> None: ...
