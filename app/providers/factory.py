"""Provider construction helpers from resolved settings (architecture §4, §5; roadmap 2.6)."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from app.providers.chat import (
    AnthropicChatProvider,
    ChatProvider,
    GoogleGeminiChatProvider,
    OpenAICompatibleChatProvider,
)
from app.providers.embeddings import (
    EmbeddingProvider,
    GoogleGeminiEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from app.providers.registry import get_provider_spec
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
    provider_id = _str_val(config, "chat_provider", "openai_compatible")
    spec = get_provider_spec(provider_id)
    base_url = _str_val(config, "chat_base_url") or spec.default_base_url
    model_id = _str_val(config, "chat_model_id")
    api_key = _str_val(config, "chat_api_key") or None

    if spec.adapter == "anthropic":
        return AnthropicChatProvider(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            fallback_models=spec.chat_fallback_models,
            transport=transport,
        )

    if spec.adapter == "google":
        return GoogleGeminiChatProvider(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            transport=transport,
        )

    return OpenAICompatibleChatProvider(
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        provider_id=spec.id,
        extra_headers=dict(spec.extra_headers) or None,
        models_path=spec.chat_models_path,
        fallback_models=spec.chat_fallback_models,
        verify_completion=spec.id != "openai_compatible",
        transport=transport,
    )


def build_embedding_provider(
    config: Mapping[str, object],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingProvider:
    """Build the configured embedding provider adapter from resolved settings."""
    provider_id = _str_val(config, "embedding_provider", "openai_compatible")
    spec = get_provider_spec(provider_id)
    base_url = _str_val(config, "embedding_base_url") or spec.default_base_url
    model_id = _str_val(config, "embedding_model_id")
    api_key = _str_val(config, "embedding_api_key") or None
    dim = _int_val(config, "embedding_dim", 0)
    prefix_query = _str_val(config, "embedding_prefix_query")
    prefix_passage = _str_val(config, "embedding_prefix_passage")

    if spec.adapter == "google":
        return GoogleGeminiEmbeddingProvider(
            base_url=base_url,
            model_id=model_id,
            api_key=api_key,
            dim=dim,
            prefix_query=prefix_query,
            prefix_passage=prefix_passage,
            transport=transport,
        )

    return OpenAICompatibleEmbeddingProvider(
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        dim=dim,
        prefix_query=prefix_query,
        prefix_passage=prefix_passage,
        extra_headers=dict(spec.extra_headers) or None,
        models_path=spec.embedding_models_path,
        fallback_models=spec.embedding_fallback_models,
        filter_embedding_models=spec.filter_embedding_models,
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
