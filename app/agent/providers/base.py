"""Provider-independent messages, completed tool requests and stream events."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.memory.context.budget import Counter


class ProviderError(Exception):
    """Only expose stable diagnostics, never provider bodies or credentials."""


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
