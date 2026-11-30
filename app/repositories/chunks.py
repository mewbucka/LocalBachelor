"""ChunkRepository: owner-scoped chunk reads (architecture §3, §7, §11; roadmap 3.7, 3.8).

Always filters by ``owner_id`` inside the repository and joins/filters to
``sources.active_index_version`` for active-version reads so in-flight or
abandoned builds are never served to readers.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Chunk, Source
from app.repositories.base import TenantScopedRepository


class ChunkRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Chunk` rows."""

    model = Chunk
    tenant_column = Chunk.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list_active_for_source(
        self,
        source: Source,
        *,
        leaves_only: bool = False,
    ) -> list[Chunk]:
        """Return chunks belonging to ``source``'s active ``index_version``."""
        self._require_bound()
        if source.owner_id != self._owner_id or source.active_index_version is None:
            return []
        stmt = (
            self._scoped(
                select(Chunk).where(
                    Chunk.source_id == source.id,
                    Chunk.index_version == source.active_index_version,
                )
            )
            .order_by(Chunk.char_start.asc(), Chunk.id.asc())
        )
        rows = list(self._session.scalars(stmt))
        if not leaves_only:
            return rows
        parent_ids = {c.parent_id for c in rows if c.parent_id is not None}
        return [c for c in rows if c.id not in parent_ids]

    def get_for_source(
        self,
        source: Source,
        chunk_id: int,
        *,
        active_only: bool = True,
    ) -> Chunk | None:
        """Fetch one chunk belonging to ``source`` and the bound owner."""
        self._require_bound()
        if source.owner_id != self._owner_id:
            return None
        stmt = self._scoped(
            select(Chunk).where(
                Chunk.id == chunk_id,
                Chunk.source_id == source.id,
            )
        )
        if active_only:
            if source.active_index_version is None:
                return None
            stmt = stmt.where(Chunk.index_version == source.active_index_version)
        return self._session.scalar(stmt)

    def get_by_id(self, chunk_id: int) -> Chunk | None:
        """Fetch a chunk by ID within the bound tenant."""
        self._require_bound()
        stmt = self._scoped(select(Chunk).where(Chunk.id == chunk_id))
        return self._session.scalar(stmt)

    def count_active_by_sources(self, sources: Sequence[Source]) -> dict[int, int]:
        """Return ``{source_id: active_leaf_chunk_count}`` for ``sources``."""
        self._require_bound()
        counts: dict[int, int] = {}
        for src in sources:
            if src.owner_id != self._owner_id or src.active_index_version is None:
                counts[src.id] = 0
                continue
            parent_subq = (
                select(Chunk.parent_id)
                .where(
                    Chunk.owner_id == self._owner_id,
                    Chunk.source_id == src.id,
                    Chunk.index_version == src.active_index_version,
                    Chunk.parent_id.is_not(None),
                )
                .scalar_subquery()
            )
            stmt = self._scoped(
                select(func.count(Chunk.id)).where(
                    Chunk.source_id == src.id,
                    Chunk.index_version == src.active_index_version,
                    Chunk.id.not_in(parent_subq),
                )
            )
            counts[src.id] = int(self._session.scalar(stmt) or 0)
        return counts
