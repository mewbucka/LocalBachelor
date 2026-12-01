"""add conversation compaction columns

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-01 21:00:00.000000

Non-destructive context compaction:
- conversations.compaction_summary: nullable text holding the rolling summary
  of older turns;
- conversations.compacted_up_to_message_id: nullable FK to messages.id marking
  the inclusive boundary of compacted messages (old messages stay intact in DB).
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.add_column(sa.Column("compaction_summary", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("compacted_up_to_message_id", sa.Integer(), nullable=True)
        )
        batch_op.create_foreign_key(
            "fk_conversations_compacted_up_to_message_id",
            "messages",
            ["compacted_up_to_message_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("conversations") as batch_op:
        batch_op.drop_constraint(
            "fk_conversations_compacted_up_to_message_id", type_="foreignkey"
        )
        batch_op.drop_column("compacted_up_to_message_id")
        batch_op.drop_column("compaction_summary")
