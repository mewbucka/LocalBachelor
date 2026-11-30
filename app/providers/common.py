"""Shared provider types and conservative token estimation (architecture §4, §17).

Open Decision #2 (architecture §17): when a provider does not expose a native
tokenizer, both chat context budgeting and embedding chunk sizing fall back to
a conservative, Cyrillic-safe character-to-token ratio of
``CHARS_PER_TOKEN_FALLBACK = 2.0`` chars/token (ceiling). English text
typically averages ~3.5-4 chars/token, but Ukrainian/Cyrillic text commonly
tokenizes to ~1.5-2.5 chars/token under standard BPE/SentencePiece models; using
4 chars/token would silently overflow context windows and chunk limits on
Ukrainian documents.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: Conservative Cyrillic-safe chars-per-token fallback (architecture §17 item 2).
CHARS_PER_TOKEN_FALLBACK: float = 2.0

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def normalize_base_url(base_url: str) -> str:
    """Normalize a provider base URL: strip whitespace/trailing slashes and prepend ``http://``
    when the user omits the scheme (e.g. ``192.168.1.100:8081/v1``).
    """
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if not _URL_SCHEME_RE.match(cleaned):
        cleaned = f"http://{cleaned}"
    return cleaned


def estimate_tokens_fallback(text: str) -> int:
    """Estimate token count conservatively without a model-specific tokenizer.

    Returns ``0`` for an empty string and ``ceil(len(text) / 2.0)`` otherwise,
    guaranteeing at least ``1`` token for any non-empty input and safe headroom
    for Ukrainian/Cyrillic text.
    """
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN_FALLBACK)


@dataclass(frozen=True)
class ConnectionStatus:
    """Outcome of a provider ``test_connection()`` probe (architecture §4, §5).

    ``ok`` is True when the provider endpoint is reachable and usable. When
    False, ``error`` carries a stable machine-readable code (``not_configured``,
    ``timeout``, ``connection_error``, ``auth_error``, ``model_not_found``,
    ``dim_mismatch``, ``http_error``, ``invalid_response``, ``blocked``,
    ``provider_error``) and ``detail`` carries a short diagnostic string.
    """

    ok: bool
    error: str | None = None
    detail: str = ""
    model_id: str | None = None
    version: str | None = None
    dim: int | None = None
    models: tuple[str, ...] = ()
