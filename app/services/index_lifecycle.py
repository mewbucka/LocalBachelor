"""Index lifecycle management & garbage collection (architecture §5, §7, §17 #5; roadmap 3.8).

Resolves Open Decision #5 (retired index version retention):
- **Abandoned builds** (failure, cancellation, or hard crash mid-indexing):
  bulk rows (``chunks``, ``vec0``, ``chunks_fts``) are purged immediately on
  failure and during startup reclaim; the lightweight ``index_builds`` row
  stays as an audit record with ``state='abandoned'``.
- **Retired builds** (superseded after an atomic swap): bulk rows are purged
  immediately AFTER the atomic swap commits (single-file SQLite WAL stays
  compact across repeated re-indexes), while the ``index_builds`` row stays
  with ``state='retired'``.
- **Safety invariant**: ``purge_build_rows`` and ``reclaim_stale_builds_and_gc``
  NEVER delete rows matching a source's ``active_index_version``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from app.models import Chunk, IndexBuild, Source
from app.models.base import utc_now_iso
from app.providers.embeddings.base import EmbeddingFingerprint
from app.providers.vectorstore.fts5 import (
    delete_fts_by_source_version,
    delete_vec_by_source_version,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GCReport:
    """Summary of one index garbage-collection pass."""

    stale_builds_abandoned: int = 0
    abandoned_builds_cleaned: int = 0
    retired_builds_cleaned: int = 0
    chunks_deleted: int = 0


def purge_build_rows(session: Session, source_id: int, index_version: int) -> int:
    """Delete all ``chunks``, ``vec0``, and ``chunks_fts`` rows for ``(source_id, index_version)``.

    Refuses to purge if ``index_version`` is currently the source's
    ``active_index_version`` (defense-in-depth against accidental active purge).
    Returns the number of ``chunks`` rows deleted.
    """
    source = session.get(Source, source_id)
    if source is not None and source.active_index_version == index_version:
        raise RuntimeError(
            f"Refusing to purge active index_version={index_version} for source {source_id}"
        )

    conn = session.connection()
    delete_fts_by_source_version(conn, source_id, index_version)
    delete_vec_by_source_version(conn, source_id, index_version)

    # Delete children before parents to satisfy parent_id self-referential FK cleanly.
    child_res = session.execute(
        delete(Chunk).where(
            Chunk.source_id == source_id,
            Chunk.index_version == index_version,
            Chunk.parent_id.is_not(None),
        )
    )
    parent_res = session.execute(
        delete(Chunk).where(
            Chunk.source_id == source_id,
            Chunk.index_version == index_version,
            Chunk.parent_id.is_(None),
        )
    )
    session.flush()
    return int(getattr(child_res, "rowcount", 0) or 0) + int(
        getattr(parent_res, "rowcount", 0) or 0
    )


def reclaim_stale_builds_and_gc(
    session_factory: sessionmaker[Session],
    *,
    gc_retired: bool = True,
) -> GCReport:
    """Abandon any stranded ``building`` builds on startup and GC abandoned/retired bulk rows."""
    session = session_factory()
    try:
        now = utc_now_iso()
        stale_abandoned = 0
        abandoned_cleaned = 0
        retired_cleaned = 0
        total_chunks_deleted = 0

        # 1. Reclaim any builds stranded in 'building' (e.g. process crash mid-indexing).
        stranded = list(
            session.scalars(select(IndexBuild).where(IndexBuild.state == "building"))
        )
        for build in stranded:
            source = session.get(Source, build.source_id)
            if source is not None and source.active_index_version == build.index_version:
                # Defensive: if swap somehow succeeded, normalize build state.
                build.state = "active"
                build.finished_at = build.finished_at or now
                continue
            build.state = "abandoned"
            build.finished_at = now
            stale_abandoned += 1
            if source is not None:
                source.status = "ready" if source.active_index_version is not None else "failed"
                source.updated_at = now

        session.flush()

        # 2. GC abandoned (and optionally retired) builds that still have leftover rows.
        target_states = ("abandoned", "retired") if gc_retired else ("abandoned",)
        candidates = list(
            session.scalars(select(IndexBuild).where(IndexBuild.state.in_(target_states)))
        )
        for build in candidates:
            source = session.get(Source, build.source_id)
            if source is not None and source.active_index_version == build.index_version:
                continue
            has_chunks = session.scalar(
                select(func.count(Chunk.id)).where(
                    Chunk.source_id == build.source_id,
                    Chunk.index_version == build.index_version,
                )
            )
            deleted = purge_build_rows(session, build.source_id, build.index_version)
            total_chunks_deleted += deleted
            if deleted > 0 or (has_chunks or 0) > 0:
                if build.state == "abandoned":
                    abandoned_cleaned += 1
                else:
                    retired_cleaned += 1

        session.commit()
        report = GCReport(
            stale_builds_abandoned=stale_abandoned,
            abandoned_builds_cleaned=abandoned_cleaned,
            retired_builds_cleaned=retired_cleaned,
            chunks_deleted=total_chunks_deleted,
        )
        if stale_abandoned or total_chunks_deleted:
            logger.info(
                "index lifecycle GC completed",
                extra={
                    "stale_builds_abandoned": report.stale_builds_abandoned,
                    "abandoned_builds_cleaned": report.abandoned_builds_cleaned,
                    "retired_builds_cleaned": report.retired_builds_cleaned,
                    "chunks_deleted": report.chunks_deleted,
                },
            )
        return report
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def needs_reindex(
    session: Session,
    source: Source,
    *,
    file_sha256: str | None = None,
    parser_version: str | None = None,
    chunk_config_version: int | None = None,
    embedding_fingerprint: EmbeddingFingerprint | None = None,
) -> bool:
    """Return True if ``source`` requires a full re-index under §5 and §7 rules.

    Triggers:
    1. No active index version or missing active ``IndexBuild`` row;
    2. ``file_sha256`` changed;
    3. ``parser_version`` bumped;
    4. ``chunk_config_version`` changed;
    5. Embedding fingerprint incompatible (``model_id``, ``dim``, ``normalize``,
       ``prefix_query``, or ``prefix_passage`` differs).
    """
    if source.active_index_version is None:
        return True
    build = session.scalar(
        select(IndexBuild).where(
            IndexBuild.source_id == source.id,
            IndexBuild.index_version == source.active_index_version,
        )
    )
    if build is None:
        return True
    if file_sha256 is not None and build.file_sha256 != file_sha256:
        return True
    if parser_version is not None and build.parser_version != parser_version:
        return True
    if chunk_config_version is not None and build.chunk_config_version != chunk_config_version:
        return True
    if embedding_fingerprint is not None:
        built_fp = EmbeddingFingerprint(
            model_id=build.embedding_model_id,
            dim=build.embedding_dim,
            normalize="l2",
            prefix_query=build.embedding_prefix_query,
            prefix_passage=build.embedding_prefix_passage,
        )
        # Allow dim=0 on an unprobed provider config to compare only model/prefixes/normalize.
        target_fp = (
            EmbeddingFingerprint(
                model_id=embedding_fingerprint.model_id,
                dim=build.embedding_dim,
                normalize=embedding_fingerprint.normalize,
                prefix_query=embedding_fingerprint.prefix_query,
                prefix_passage=embedding_fingerprint.prefix_passage,
            )
            if embedding_fingerprint.dim == 0
            else embedding_fingerprint
        )
        if not built_fp.is_compatible(target_fp):
            return True
    return False
