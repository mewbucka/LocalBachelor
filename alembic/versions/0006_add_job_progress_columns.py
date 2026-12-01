"""add job progress tracking columns

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-01 21:15:00.000000

Live document ingestion progress tracking:
- jobs.progress_stage: extracting | chunking | embedding | indexing
- jobs.progress_current: current completed items in the stage
- jobs.progress_total: total items in the stage
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.add_column(sa.Column("progress_stage", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("progress_current", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("progress_total", sa.Integer(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("jobs") as batch_op:
        batch_op.drop_column("progress_total")
        batch_op.drop_column("progress_current")
        batch_op.drop_column("progress_stage")
