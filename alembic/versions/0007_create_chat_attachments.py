"""create chat_attachments table for direct full-document chat context

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-02 15:20:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chat_attachments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "owner_id",
            sa.Integer(),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "project_id",
            sa.Integer(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "conversation_id",
            sa.Integer(),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "message_id",
            sa.Integer(),
            sa.ForeignKey("messages.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column(
            "mime_type",
            sa.String(length=128),
            nullable=False,
            server_default="application/octet-stream",
        ),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("token_estimate", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.String(length=32), nullable=False),
    )
    op.create_index("ix_chat_attachments_owner_id", "chat_attachments", ["owner_id"])
    op.create_index("ix_chat_attachments_project_id", "chat_attachments", ["project_id"])
    op.create_index("ix_chat_attachments_conversation_id", "chat_attachments", ["conversation_id"])
    op.create_index("ix_chat_attachments_message_id", "chat_attachments", ["message_id"])
    op.create_index(
        "ix_chat_attachments_conv_owner_msg",
        "chat_attachments",
        ["conversation_id", "owner_id", "message_id"],
    )
    op.create_index(
        "ix_chat_attachments_proj_owner",
        "chat_attachments",
        ["project_id", "owner_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_chat_attachments_proj_owner", table_name="chat_attachments")
    op.drop_index("ix_chat_attachments_conv_owner_msg", table_name="chat_attachments")
    op.drop_index("ix_chat_attachments_message_id", table_name="chat_attachments")
    op.drop_index("ix_chat_attachments_conversation_id", table_name="chat_attachments")
    op.drop_index("ix_chat_attachments_project_id", table_name="chat_attachments")
    op.drop_index("ix_chat_attachments_owner_id", table_name="chat_attachments")
    op.drop_table("chat_attachments")
