from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from ..models import TurnStatus


class Source(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")
    chunk_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1)
    url: HttpUrl
    section: str | None = None


class MessageView(BaseModel):
    id: UUID
    turn_id: UUID
    sequence: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    status: TurnStatus
    citations: list[Source]

    @field_validator("created_at")
    @classmethod
    def utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)


class MessagePage(BaseModel):
    items: list[MessageView]
    next_cursor: int | None
