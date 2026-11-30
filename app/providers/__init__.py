"""Provider protocols and adapters (architecture §4, §5; Phase 2)."""

from __future__ import annotations

from app.providers.common import (
    CHARS_PER_TOKEN_FALLBACK,
    ConnectionStatus,
    estimate_tokens_fallback,
)

__all__ = [
    "CHARS_PER_TOKEN_FALLBACK",
    "ConnectionStatus",
    "estimate_tokens_fallback",
]
