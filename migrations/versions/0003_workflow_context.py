"""Link clarifications to prior turns without persisting model prompts."""

import sqlalchemy as sa
from alembic import op

revision = "0003_workflow_context"
down_revision = "0002_memory"


def upgrade():
    op.add_column("chat_turns", sa.Column("workflow_context", sa.JSON(), nullable=True))


def downgrade():
    op.drop_column("chat_turns", "workflow_context")
