"""Embedding provider protocol and adapters (architecture §4, §5; roadmap 2.4)."""

from __future__ import annotations

from app.providers.embeddings.base import (
    EmbeddingFingerprint,
    EmbeddingKind,
    EmbeddingProvider,
    EmbeddingProviderError,
    l2_normalize,
)
from app.providers.embeddings.google import GoogleGeminiEmbeddingProvider
from app.providers.embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider

__all__ = [
    "EmbeddingFingerprint",
    "EmbeddingKind",
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "GoogleGeminiEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "l2_normalize",
]
