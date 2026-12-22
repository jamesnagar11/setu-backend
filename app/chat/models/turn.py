from datetime import datetime
from enum import StrEnum
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    DateTime,
    Enum,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

from .chat import now


class TurnStatus(StrEnum):
    pending = "pending"
    running = "running"
    completed = "completed"
    interrupted = "interrupted"
    failed = "failed"


class Turn(Base):
    __tablename__ = "chat_turns"
    __table_args__ = (
        ForeignKeyConstraint(
            ["chat_id", "session_id"],
            ["chat_sessions.chat_id", "chat_sessions.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("chat_id", "request_id"),
        UniqueConstraint("chat_id", "id"),
        Index("ix_chat_turns_session", "session_id"),
    )
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    chat_id: Mapped[UUID]
    session_id: Mapped[UUID]
    request_id: Mapped[str] = mapped_column(String(128))
    status: Mapped[TurnStatus] = mapped_column(
        Enum(TurnStatus, native_enum=False, create_constraint=True),
        default=TurnStatus.pending,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    workflow_context: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
