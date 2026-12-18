from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

from .chat import now


class Role(StrEnum):
    system = "system"
    user = "user"
    assistant = "assistant"
    tool = "tool"


class Message(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["chat_id", "turn_id"],
            ["chat_turns.chat_id", "chat_turns.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("chat_id", "sequence"),
        Index("ix_chat_message_role_seq", "chat_id", "role", "sequence"),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    chat_id: Mapped[UUID]
    turn_id: Mapped[UUID] = mapped_column(index=True)
    sequence: Mapped[int]
    role: Mapped[Role] = mapped_column(
        Enum(Role, native_enum=False, create_constraint=True)
    )
    content: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    citations: Mapped[list["Citation"]] = relationship(
        lazy="raise", order_by="Citation.position", passive_deletes="all"
    )


class ToolCall(Base):
    __tablename__ = "chat_tool_calls"
    __table_args__ = (UniqueConstraint("turn_id", "call_id"),)
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    turn_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_turns.id", ondelete="CASCADE")
    )
    call_id: Mapped[str] = mapped_column(String(128))
    name: Mapped[str] = mapped_column(String(128))
    arguments: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16))
    request_message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"), unique=True
    )
    result_message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"), unique=True
    )


class Citation(Base):
    __tablename__ = "chat_citations"
    __table_args__ = (UniqueConstraint("message_id", "position"),)
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE")
    )
    position: Mapped[int]
    chunk_id: Mapped[str] = mapped_column(String(128))
    title: Mapped[str]
    url: Mapped[str]
    section: Mapped[str | None]
