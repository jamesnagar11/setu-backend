"""Add versioned conversation summaries and ordered history lookup."""

import sqlalchemy as sa
from alembic import op

revision = "0002_memory"
down_revision = "0001_chats"


def upgrade():
    op.create_table(
        "chat_summaries",
        sa.Column(
            "chat_id",
            sa.Uuid(),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("version", sa.Integer(), primary_key=True),
        sa.Column("from_seq", sa.Integer(), nullable=False),
        sa.Column("through_seq", sa.Integer(), nullable=False),
        sa.Column("last_message_seq", sa.Integer(), nullable=False),
        sa.Column("content", sa.String(), nullable=False),
        sa.Column("summarizer", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "version > 0 AND from_seq > 0 AND through_seq >= from_seq",
            name="ck_summary_range",
        ),
    )
    op.create_index(
        "ix_chat_message_role_seq", "chat_messages", ["chat_id", "role", "sequence"]
    )


def downgrade():
    op.drop_index("ix_chat_message_role_seq", table_name="chat_messages")
    op.drop_table("chat_summaries")
