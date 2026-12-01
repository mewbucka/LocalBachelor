"""Provider construction helpers from resolved settings (architecture §4, §5; roadmap 2.6)."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from app.providers.chat import ChatProvider, OpenAICompatibleChatProvider
from app.providers.embeddings import EmbeddingProvider, OpenAICompatibleEmbeddingProvider
from app.providers.reranker import IdentityReranker, Reranker
from app.providers.search import (
    DuckDuckGoSearchProvider,
    SearchProvider,
    SearXNGSearchProvider,
)


def _str_val(config: Mapping[str, object], key: str, default: str = "") -> str:
    raw = config.get(key)
    return raw if isinstance(raw, str) else default


def _int_val(config: Mapping[str, object], key: str, default: int = 0) -> int:
    raw = config.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int):
        return default
    return raw


def build_chat_provider(
    config: Mapping[str, object],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ChatProvider:
    """Build the configured chat provider adapter from resolved settings."""
    api_key = _str_val(config, "chat_api_key") or None
    return OpenAICompatibleChatProvider(
        base_url=_str_val(config, "chat_base_url"),
        model_id=_str_val(config, "chat_model_id"),
        api_key=api_key,
        transport=transport,
    )


def build_embedding_provider(
    config: Mapping[str, object],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingProvider:
    """Build the configured embedding provider adapter from resolved settings."""
    api_key = _str_val(config, "embedding_api_key") or None
    return OpenAICompatibleEmbeddingProvider(
        base_url=_str_val(config, "embedding_base_url"),
        model_id=_str_val(config, "embedding_model_id"),
        api_key=api_key,
        dim=_int_val(config, "embedding_dim", 0),
        prefix_query=_str_val(config, "embedding_prefix_query"),
        prefix_passage=_str_val(config, "embedding_prefix_passage"),
        transport=transport,
    )


def build_search_provider(
    config: Mapping[str, object],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> SearchProvider:
    """Build the configured search provider adapter from resolved settings."""
    provider = _str_val(config, "search_provider", "duckduckgo")
    if provider == "searxng":
        return SearXNGSearchProvider(
            base_url=_str_val(config, "searxng_url"),
            transport=transport,
        )
    return DuckDuckGoSearchProvider(transport=transport)


def build_reranker(config: Mapping[str, object] | None = None) -> Reranker:
    """Build the configured reranker (v1: identity stub; v2: pluggable rerankers)."""
    del config
    return IdentityReranker()
