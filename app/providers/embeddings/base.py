"""EmbeddingProvider protocol, fingerprint, and L2 normalization (architecture §5)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from app.providers.common import ConnectionStatus

EmbeddingKind = Literal["query", "passage"]


@dataclass(frozen=True)
class EmbeddingFingerprint:
    """Index compatibility tuple (architecture §5).

    An index built with one fingerprint cannot be reused by a provider whose
    tuple differs in ``model_id``, ``dim``, ``normalize``, ``prefix_query``,
    or ``prefix_passage`` — any change requires a full re-index.
    """

    model_id: str
    dim: int
    normalize: str = "l2"
    prefix_query: str = ""
    prefix_passage: str = ""

    def is_compatible(self, other: EmbeddingFingerprint) -> bool:
        """True iff both fingerprints produce comparable vector spaces."""
        return self == other


class EmbeddingProviderError(RuntimeError):
    """Structured error raised by an embedding provider."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int | None = None,
        expected_dim: int | None = None,
        actual_dim: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.expected_dim = expected_dim
        self.actual_dim = actual_dim


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalize a dense vector for cosine similarity (architecture §5).

    Rejects empty vectors, non-finite values (NaN/Inf), and zero-norm vectors
    so invalid vectors never reach ``sqlite-vec``.
    """
    if not vector:
        raise EmbeddingProviderError("invalid_response", "Embedding vector is empty")

    floats: list[float] = []
    sum_sq = 0.0
    for item in vector:
        if isinstance(item, bool) or not isinstance(item, int | float):
            raise EmbeddingProviderError(
                "invalid_response", "Embedding vector contains a non-numeric value"
            )
        val = float(item)
        if not math.isfinite(val):
            raise EmbeddingProviderError(
                "invalid_response", "Embedding vector contains non-finite values"
            )
        floats.append(val)
        sum_sq += val * val

    norm = math.sqrt(sum_sq)
    if norm == 0.0:
        raise EmbeddingProviderError("invalid_response", "Embedding vector has zero norm")
    return [v / norm for v in floats]


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol implemented by all embedding adapters (architecture §4, §5)."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the served embedding model."""
        ...

    @property
    def dim(self) -> int:
        """Vector dimension (``0`` until detected if not preconfigured)."""
        ...

    @property
    def normalize(self) -> str:
        """Normalization applied to all returned vectors (``"l2"``)."""
        ...

    @property
    def prefix_query(self) -> str:
        """Prefix prepended to ``kind="query"`` inputs."""
        ...

    @property
    def prefix_passage(self) -> str:
        """Prefix prepended to ``kind="passage"`` inputs."""
        ...

    @property
    def fingerprint(self) -> EmbeddingFingerprint:
        """Index compatibility tuple for this provider configuration."""
        ...

    async def embed(
        self,
        texts: Sequence[str],
        kind: EmbeddingKind = "passage",
    ) -> list[list[float]]:
        """Embed one or more texts in batches and return L2-normalized vectors."""
        ...

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count in the embedding tokenizer (fallback: §17 #2)."""
        ...

    async def test_connection(self) -> ConnectionStatus:
        """Probe reachability and verify embedding dimension without raising."""
        ...
