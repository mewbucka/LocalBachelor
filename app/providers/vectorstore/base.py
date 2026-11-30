"""VectorStore protocol and shared record/hit types (architecture §4; roadmap 3.6)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class VectorRecord:
    """One L2-normalized vector entry keyed by ``chunks.id``."""

    chunk_id: int
    vector: Sequence[float]
    source_id: int
    owner_id: int
    index_version: int


@dataclass(frozen=True)
class VectorHit:
    """One KNN search result (cosine distance + similarity score)."""

    chunk_id: int
    distance: float
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Pluggable vector store interface (v1: SQLiteVecStore; Qdrant later)."""

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        ...

    def delete(self, ids: Sequence[int]) -> None:
        ...

    def knn(
        self,
        vector: Sequence[float],
        k: int,
        *,
        filters: Mapping[str, object] | None = None,
    ) -> list[VectorHit]:
        ...

    def count(self) -> int:
        ...
