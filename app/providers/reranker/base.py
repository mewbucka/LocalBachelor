"""Reranker protocol and v1 identity stub (architecture §4, §6; roadmap 4.5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypeVar, runtime_checkable


class HasText(Protocol):
    """Minimum structural contract for a rerankable chunk."""

    @property
    def text(self) -> str:
        ...


TChunk = TypeVar("TChunk", bound=HasText)


@runtime_checkable
class Reranker(Protocol):
    """Pluggable chunk reranker interface (v1: identity stub; v2: cross-encoder/API)."""

    @property
    def provider_name(self) -> str:
        """Stable identifier of this reranker implementation."""
        ...

    async def rerank(self, query: str, chunks: Sequence[TChunk]) -> list[TChunk]:
        """Reorder retrieved candidate chunks for ``query``."""
        ...


class IdentityReranker:
    """v1 no-op reranker preserving the fused RRF order verbatim."""

    @property
    def provider_name(self) -> str:
        return "identity"

    async def rerank(self, query: str, chunks: Sequence[TChunk]) -> list[TChunk]:
        del query
        return list(chunks)
