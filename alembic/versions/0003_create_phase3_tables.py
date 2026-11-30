"""create phase 3 tables (projects, sources, chunks, index_builds, jobs, fts5, vec0)

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-30 23:30:00.000000

Phase 3 schema (roadmap 3.1, architecture §3, §7, §10):
- relational tables: projects, sources, chunks, index_builds, jobs;
- FTS5 virtual table ``chunks_fts`` with ``unicode61`` tokenizer (§17 item 3);
- sqlite-vec ``vec0`` virtual table ``chunks_vec`` (cosine distance metric).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from app.db.vec import DEFAULT_VEC_DIM, fts5_table_ddl, vec0_table_ddl

# revision identifiers, used by Alembic.
revision: str = '0003'
down_revision: Union[str, None] = '0002'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'projects',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column(
            'owner_id',
            sa.Integer(),
            sa.ForeignKey('users.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('created_at', sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_projects_owner_id'), 'projects', ['owner_id'], unique=False)

    op.create_table(
        'sources',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column(
            'project_id',
            sa.Integer(),
            sa.ForeignKey('projects.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column(
            'owner_id',
            sa.Integer(),
            sa.ForeignKey('users.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column('kind', sa.String(length=16), nullable=False),
        sa.Column('title', sa.String(length=500), nullable=False),
        sa.Column('url', sa.Text(), nullable=True),
        sa.Column('retrieved_at', sa.String(length=32), nullable=True),
        sa.Column('published_at', sa.String(length=64), nullable=True),
        sa.Column('file_path', sa.Text(), nullable=True),
        sa.Column('file_sha256', sa.String(length=64), nullable=False),
        sa.Column('content_sha256', sa.String(length=64), nullable=False),
        sa.Column('parser_version', sa.String(length=64), nullable=False),
        sa.Column('active_index_version', sa.Integer(), nullable=True),
        sa.Column('status', sa.String(length=16), server_default='queued', nullable=False),
        sa.Column('page_count', sa.Integer(), nullable=True),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.String(length=32), nullable=False),
        sa.Column('updated_at', sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_sources_project_id'), 'sources', ['project_id'], unique=False)
    op.create_index(op.f('ix_sources_owner_id'), 'sources', ['owner_id'], unique=False)
    op.create_index('ix_sources_project_owner', 'sources', ['project_id', 'owner_id'], unique=False)
    op.create_index(
        'ix_sources_url_dedupe', 'sources', ['project_id', 'url', 'content_sha256'], unique=False
    )

    op.create_table(
        'chunks',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column(
            'source_id',
            sa.Integer(),
            sa.ForeignKey('sources.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column(
            'owner_id',
            sa.Integer(),
            sa.ForeignKey('users.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column(
            'parent_id',
            sa.Integer(),
            sa.ForeignKey('chunks.id', ondelete='CASCADE'),
            nullable=True,
        ),
        sa.Column('index_version', sa.Integer(), nullable=False),
        sa.Column('file_sha256', sa.String(length=64), nullable=False),
        sa.Column('parser_version', sa.String(length=64), nullable=False),
        sa.Column('chunk_config_version', sa.Integer(), nullable=False),
        sa.Column('embedding_model_id', sa.String(length=255), nullable=False),
        sa.Column('embedding_dim', sa.Integer(), nullable=False),
        sa.Column('lang', sa.String(length=16), nullable=False),
        sa.Column('page', sa.Integer(), nullable=True),
        sa.Column('char_start', sa.Integer(), nullable=False),
        sa.Column('char_end', sa.Integer(), nullable=False),
        sa.Column('token_count', sa.Integer(), nullable=False),
        sa.Column('heading_path', sa.String(length=512), nullable=False),
        sa.Column('text', sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_chunks_source_id'), 'chunks', ['source_id'], unique=False)
    op.create_index(op.f('ix_chunks_owner_id'), 'chunks', ['owner_id'], unique=False)
    op.create_index(op.f('ix_chunks_parent_id'), 'chunks', ['parent_id'], unique=False)
    op.create_index('ix_chunks_source_version', 'chunks', ['source_id', 'index_version'], unique=False)
    op.create_index(
        'ix_chunks_owner_source_version',
        'chunks',
        ['owner_id', 'source_id', 'index_version'],
        unique=False,
    )

    op.create_table(
        'index_builds',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column(
            'source_id',
            sa.Integer(),
            sa.ForeignKey('sources.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column('index_version', sa.Integer(), nullable=False),
        sa.Column('embedding_model_id', sa.String(length=255), nullable=False),
        sa.Column('embedding_dim', sa.Integer(), nullable=False),
        sa.Column('embedding_prefix_query', sa.String(length=255), nullable=False),
        sa.Column('embedding_prefix_passage', sa.String(length=255), nullable=False),
        sa.Column('chunk_config_version', sa.Integer(), nullable=False),
        sa.Column('parser_version', sa.String(length=64), nullable=False),
        sa.Column('file_sha256', sa.String(length=64), nullable=False),
        sa.Column('state', sa.String(length=16), server_default='building', nullable=False),
        sa.Column('created_at', sa.String(length=32), nullable=False),
        sa.Column('finished_at', sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('source_id', 'index_version'),
    )
    op.create_index(op.f('ix_index_builds_source_id'), 'index_builds', ['source_id'], unique=False)

    op.create_table(
        'jobs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column(
            'owner_id',
            sa.Integer(),
            sa.ForeignKey('users.id', ondelete='CASCADE'),
            nullable=False,
        ),
        sa.Column('kind', sa.String(length=64), nullable=False),
        sa.Column('payload', sa.Text(), nullable=False),
        sa.Column('state', sa.String(length=16), server_default='queued', nullable=False),
        sa.Column('attempt_id', sa.Integer(), server_default='0', nullable=False),
        sa.Column('attempt_token', sa.String(length=64), nullable=True),
        sa.Column('attempts', sa.Integer(), server_default='0', nullable=False),
        sa.Column('max_retries', sa.Integer(), server_default='3', nullable=False),
        sa.Column('error', sa.Text(), nullable=True),
        sa.Column('created_at', sa.String(length=32), nullable=False),
        sa.Column('started_at', sa.String(length=32), nullable=True),
        sa.Column('finished_at', sa.String(length=32), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_jobs_owner_id'), 'jobs', ['owner_id'], unique=False)
    op.create_index(op.f('ix_jobs_state'), 'jobs', ['state'], unique=False)
    op.create_index('ix_jobs_state_created', 'jobs', ['state', 'created_at'], unique=False)

    op.execute(sa.text(fts5_table_ddl()))
    op.execute(sa.text(vec0_table_ddl(DEFAULT_VEC_DIM)))


def downgrade() -> None:
    op.execute(sa.text('DROP TABLE IF EXISTS chunks_vec'))
    op.execute(sa.text('DROP TABLE IF EXISTS chunks_fts'))

    op.drop_index('ix_jobs_state_created', table_name='jobs')
    op.drop_index(op.f('ix_jobs_state'), table_name='jobs')
    op.drop_index(op.f('ix_jobs_owner_id'), table_name='jobs')
    op.drop_table('jobs')

    op.drop_index(op.f('ix_index_builds_source_id'), table_name='index_builds')
    op.drop_table('index_builds')

    op.drop_index('ix_chunks_owner_source_version', table_name='chunks')
    op.drop_index('ix_chunks_source_version', table_name='chunks')
    op.drop_index(op.f('ix_chunks_parent_id'), table_name='chunks')
    op.drop_index(op.f('ix_chunks_owner_id'), table_name='chunks')
    op.drop_index(op.f('ix_chunks_source_id'), table_name='chunks')
    op.drop_table('chunks')

    op.drop_index('ix_sources_url_dedupe', table_name='sources')
    op.drop_index('ix_sources_project_owner', table_name='sources')
    op.drop_index(op.f('ix_sources_owner_id'), table_name='sources')
    op.drop_index(op.f('ix_sources_project_id'), table_name='sources')
    op.drop_table('sources')

    op.drop_index(op.f('ix_projects_owner_id'), table_name='projects')
    op.drop_table('projects')
