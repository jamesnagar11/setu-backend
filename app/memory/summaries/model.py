from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from app.chat.models.chat import now
from app.db.base import Base


class Summary(Base):
    """through_seq is the inclusive user-message sequence, never an answer ID."""

    __tablename__ = "chat_summaries"
    __table_args__ = (
        CheckConstraint(
            "version > 0 AND from_seq > 0 AND through_seq >= from_seq",
            name="ck_summary_range",
        ),
    )
    chat_id: Mapped[UUID] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"), primary_key=True
    )
    version: Mapped[int] = mapped_column(primary_key=True)
    from_seq: Mapped[int]
    through_seq: Mapped[int]
    last_message_seq: Mapped[int]
    content: Mapped[str]
    summarizer: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
