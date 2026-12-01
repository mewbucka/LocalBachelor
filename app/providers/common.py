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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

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
class ModelInfo:
    """Metadata for a single model returned by a provider's model catalog."""

    id: str
    name: str | None = None
    context_length: int | None = None
    prompt_price_per_m: float | None = None
    completion_price_per_m: float | None = None
    is_free: bool = False

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"id": self.id}
        if self.name and self.name != self.id:
            out["name"] = self.name
        if self.context_length is not None:
            out["context_length"] = self.context_length
        if self.prompt_price_per_m is not None:
            out["prompt_price_per_m"] = self.prompt_price_per_m
        if self.completion_price_per_m is not None:
            out["completion_price_per_m"] = self.completion_price_per_m
        if self.is_free:
            out["is_free"] = True
        return out


@dataclass(frozen=True)
class ModelListResult:
    """Outcome of querying a provider's model catalog without raising."""

    ok: bool
    models: tuple[ModelInfo, ...] = ()
    error: str | None = None
    detail: str = ""
    is_fallback: bool = False


@runtime_checkable
class ModelCatalogProvider(Protocol):
    """Optional capability implemented by providers that expose model listing."""

    async def list_models(self) -> ModelListResult:
        """Query available models for this provider without raising."""
        ...


@dataclass(frozen=True)
class ConnectionStatus:
    """Outcome of a provider ``test_connection()`` probe (architecture §4, §5).

    ``ok`` is True when the provider endpoint is reachable and usable. When
    False, ``error`` carries a stable machine-readable code (``not_configured``,
    ``timeout``, ``connection_error``, ``auth_error``, ``model_not_found``,
    ``dim_mismatch``, ``http_error``, ``invalid_response``, ``blocked``,
    ``rate_limited``, ``provider_error``) and ``detail`` carries a short
    diagnostic string.
    """

    ok: bool
    error: str | None = None
    detail: str = ""
    model_id: str | None = None
    version: str | None = None
    dim: int | None = None
    models: tuple[str, ...] = ()


def _parse_price_per_m(raw: object) -> float | None:
    """Convert a per-token USD price (str/int/float) to USD per 1M tokens."""
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw) if isinstance(raw, int | float | str) else None
    except ValueError:
        return None
    if val is None or not math.isfinite(val) or val < 0:
        return None
    return round(val * 1_000_000.0, 6)


def parse_openai_model_items(
    payload: object,
    *,
    filter_embeddings: bool = False,
) -> tuple[ModelInfo, ...]:
    """Parse ``GET /models`` or ``GET /embeddings/models`` OpenAI/OpenRouter payloads."""
    if not isinstance(payload, Mapping):
        return ()
    raw_list = payload.get("data")
    if not isinstance(raw_list, list):
        raw_list = payload.get("models")
    if not isinstance(raw_list, list):
        return ()

    items: list[ModelInfo] = []
    seen: set[str] = set()
    for raw in raw_list:
        if not isinstance(raw, Mapping):
            continue
        raw_id = raw.get("id")
        if not isinstance(raw_id, str):
            continue
        model_id = raw_id.strip()
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)

        raw_name = raw.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None

        ctx_raw = raw.get("context_length")
        if ctx_raw is None:
            ctx_raw = raw.get("max_context_length")
        context_length = (
            ctx_raw
            if isinstance(ctx_raw, int) and not isinstance(ctx_raw, bool) and ctx_raw > 0
            else None
        )

        prompt_price: float | None = None
        completion_price: float | None = None
        pricing = raw.get("pricing")
        if isinstance(pricing, Mapping):
            prompt_price = _parse_price_per_m(pricing.get("prompt"))
            completion_price = _parse_price_per_m(pricing.get("completion"))

        is_free = model_id.endswith(":free") or (
            prompt_price is not None
            and prompt_price == 0.0
            and (completion_price is None or completion_price == 0.0)
        )

        items.append(
            ModelInfo(
                id=model_id,
                name=name,
                context_length=context_length,
                prompt_price_per_m=prompt_price,
                completion_price_per_m=completion_price,
                is_free=is_free,
            )
        )

    if filter_embeddings and items:
        embed_only = [m for m in items if "embed" in m.id.lower()]
        if embed_only:
            return tuple(embed_only)

    return tuple(items)
