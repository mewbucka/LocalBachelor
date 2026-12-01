"""Centralized API provider registry for Chat and Embeddings.

Single source of truth for all supported Chat and Embedding providers:
default base URLs, capability flags, authentication schemes, provider-specific
headers, model listing endpoints, model placeholders, and fallback model lists.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from app.providers.common import ModelInfo, detect_reasoning_support

__all__ = [
    "ANTHROPIC_FALLBACK_MODELS",
    "CHAT_PROVIDER_IDS",
    "EMBEDDING_PROVIDER_IDS",
    "JINA_FALLBACK_MODELS",
    "PROVIDER_SPECS",
    "VOYAGE_FALLBACK_MODELS",
    "AuthScheme",
    "ProviderAdapterKind",
    "ProviderSpec",
    "detect_reasoning_support",
    "get_provider_spec",
    "serialize_provider_registry",
]

ProviderAdapterKind = Literal["openai_compatible", "anthropic", "google"]
AuthScheme = Literal["bearer", "x-api-key", "x-goog-api-key"]

#: Curated fallback list of current Anthropic Claude models when ``GET /models``
#: is unavailable or the API key has not been provided yet.
ANTHROPIC_FALLBACK_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(id="claude-sonnet-4-5", name="Claude Sonnet 4.5", context_length=200_000),
    ModelInfo(id="claude-opus-4-5", name="Claude Opus 4.5", context_length=200_000),
    ModelInfo(id="claude-haiku-4-5", name="Claude Haiku 4.5", context_length=200_000),
    ModelInfo(id="claude-sonnet-4-0", name="Claude Sonnet 4", context_length=200_000),
    ModelInfo(id="claude-opus-4-0", name="Claude Opus 4", context_length=200_000),
    ModelInfo(id="claude-3-7-sonnet-latest", name="Claude 3.7 Sonnet", context_length=200_000),
    ModelInfo(id="claude-3-5-haiku-latest", name="Claude 3.5 Haiku", context_length=200_000),
)

#: Curated fallback list for Voyage AI (does not expose ``GET /v1/models``).
VOYAGE_FALLBACK_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(id="voyage-3-large", name="Voyage 3 Large", context_length=32_000),
    ModelInfo(id="voyage-3.5", name="Voyage 3.5", context_length=32_000),
    ModelInfo(id="voyage-3.5-lite", name="Voyage 3.5 Lite", context_length=32_000),
    ModelInfo(id="voyage-code-3", name="Voyage Code 3", context_length=32_000),
    ModelInfo(id="voyage-multilingual-2", name="Voyage Multilingual 2", context_length=32_000),
    ModelInfo(id="voyage-finance-2", name="Voyage Finance 2", context_length=32_000),
    ModelInfo(id="voyage-law-2", name="Voyage Law 2", context_length=16_000),
)

#: Curated fallback list for Jina AI when ``GET /v1/models`` is unavailable.
JINA_FALLBACK_MODELS: tuple[ModelInfo, ...] = (
    ModelInfo(id="jina-embeddings-v3", name="Jina Embeddings v3", context_length=8_192),
    ModelInfo(
        id="jina-embeddings-v2-base-en",
        name="Jina Embeddings v2 Base EN",
        context_length=8_192,
    ),
    ModelInfo(id="jina-clip-v2", name="Jina CLIP v2", context_length=8_192),
)


@dataclass(frozen=True)
class ProviderSpec:
    """Metadata and protocol configuration for one API provider."""

    id: str
    adapter: ProviderAdapterKind
    default_base_url: str
    supports_chat: bool
    supports_embeddings: bool
    auth_scheme: AuthScheme = "bearer"
    api_key_optional: bool = False
    supports_model_listing: bool = True
    public_model_catalog: bool = False
    supports_free_filter: bool = False
    chat_models_path: str = "/models"
    embedding_models_path: str = "/models"
    extra_headers: tuple[tuple[str, str], ...] = ()
    chat_model_placeholder: str = ""
    embedding_model_placeholder: str = ""
    chat_fallback_models: tuple[ModelInfo, ...] = ()
    embedding_fallback_models: tuple[ModelInfo, ...] = ()
    filter_embedding_models: bool = False


#: Ordered Chat provider IDs (UI dropdown order for ``01 Chat``).
CHAT_PROVIDER_IDS: tuple[str, ...] = (
    "openai_compatible",
    "openai",
    "anthropic",
    "google",
    "openrouter",
    "deepseek",
    "qwen",
    "kimi",
    "glm",
    "mistral",
    "xai",
    "groq",
    "ollama",
)

#: Ordered Embedding provider IDs (UI dropdown order for ``02 Embeddings``).
EMBEDDING_PROVIDER_IDS: tuple[str, ...] = (
    "openai_compatible",
    "openai",
    "google",
    "openrouter",
    "qwen",
    "glm",
    "mistral",
    "voyage",
    "cohere",
    "jina",
    "ollama",
)

#: Full registry keyed by stable provider ID.
PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "openai_compatible": ProviderSpec(
        id="openai_compatible",
        adapter="openai_compatible",
        default_base_url="",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        api_key_optional=True,
        chat_model_placeholder="qwen2.5-14b-instruct",
        embedding_model_placeholder="bge-m3",
    ),
    "openai": ProviderSpec(
        id="openai",
        adapter="openai_compatible",
        default_base_url="https://api.openai.com/v1",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        chat_model_placeholder="gpt-4.1-mini",
        embedding_model_placeholder="text-embedding-3-small",
        filter_embedding_models=True,
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        adapter="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        supports_chat=True,
        supports_embeddings=False,
        auth_scheme="x-api-key",
        chat_model_placeholder="claude-sonnet-4-5",
        chat_fallback_models=ANTHROPIC_FALLBACK_MODELS,
    ),
    "google": ProviderSpec(
        id="google",
        adapter="google",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="x-goog-api-key",
        chat_model_placeholder="gemini-2.5-flash",
        embedding_model_placeholder="text-embedding-004",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        adapter="openai_compatible",
        default_base_url="https://openrouter.ai/api/v1",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        public_model_catalog=True,
        supports_free_filter=True,
        chat_models_path="/models",
        embedding_models_path="/embeddings/models",
        extra_headers=(
            ("HTTP-Referer", "https://localbachelor.local"),
            ("X-Title", "LocalBachelor"),
        ),
        chat_model_placeholder="openai/gpt-4.1-mini",
        embedding_model_placeholder="openai/text-embedding-3-small",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        adapter="openai_compatible",
        default_base_url="https://api.deepseek.com/v1",
        supports_chat=True,
        supports_embeddings=False,
        auth_scheme="bearer",
        chat_model_placeholder="deepseek-chat",
    ),
    "qwen": ProviderSpec(
        id="qwen",
        adapter="openai_compatible",
        default_base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        chat_model_placeholder="qwen-plus",
        embedding_model_placeholder="text-embedding-v3",
        filter_embedding_models=True,
    ),
    "kimi": ProviderSpec(
        id="kimi",
        adapter="openai_compatible",
        default_base_url="https://api.moonshot.ai/v1",
        supports_chat=True,
        supports_embeddings=False,
        auth_scheme="bearer",
        chat_model_placeholder="kimi-k2-0711-preview",
    ),
    "glm": ProviderSpec(
        id="glm",
        adapter="openai_compatible",
        default_base_url="https://api.z.ai/api/paas/v4",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        chat_model_placeholder="glm-4.5",
        embedding_model_placeholder="embedding-3",
        filter_embedding_models=True,
    ),
    "mistral": ProviderSpec(
        id="mistral",
        adapter="openai_compatible",
        default_base_url="https://api.mistral.ai/v1",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        chat_model_placeholder="mistral-large-latest",
        embedding_model_placeholder="mistral-embed",
        filter_embedding_models=True,
    ),
    "xai": ProviderSpec(
        id="xai",
        adapter="openai_compatible",
        default_base_url="https://api.x.ai/v1",
        supports_chat=True,
        supports_embeddings=False,
        auth_scheme="bearer",
        chat_model_placeholder="grok-3-mini",
    ),
    "groq": ProviderSpec(
        id="groq",
        adapter="openai_compatible",
        default_base_url="https://api.groq.com/openai/v1",
        supports_chat=True,
        supports_embeddings=False,
        auth_scheme="bearer",
        chat_model_placeholder="llama-3.3-70b-versatile",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        adapter="openai_compatible",
        default_base_url="http://localhost:11434/v1",
        supports_chat=True,
        supports_embeddings=True,
        auth_scheme="bearer",
        api_key_optional=True,
        chat_model_placeholder="qwen3:8b",
        embedding_model_placeholder="nomic-embed-text",
    ),
    "voyage": ProviderSpec(
        id="voyage",
        adapter="openai_compatible",
        default_base_url="https://api.voyageai.com/v1",
        supports_chat=False,
        supports_embeddings=True,
        auth_scheme="bearer",
        embedding_model_placeholder="voyage-3-large",
        embedding_fallback_models=VOYAGE_FALLBACK_MODELS,
    ),
    "cohere": ProviderSpec(
        id="cohere",
        adapter="openai_compatible",
        default_base_url="https://api.cohere.ai/compatibility/v1",
        supports_chat=False,
        supports_embeddings=True,
        auth_scheme="bearer",
        embedding_model_placeholder="embed-multilingual-v3.0",
        filter_embedding_models=True,
    ),
    "jina": ProviderSpec(
        id="jina",
        adapter="openai_compatible",
        default_base_url="https://api.jina.ai/v1",
        supports_chat=False,
        supports_embeddings=True,
        auth_scheme="bearer",
        embedding_model_placeholder="jina-embeddings-v3",
        embedding_fallback_models=JINA_FALLBACK_MODELS,
        filter_embedding_models=True,
    ),
}


def get_provider_spec(provider_id: str) -> ProviderSpec:
    """Return the spec for ``provider_id``, falling back to ``openai_compatible``."""
    return PROVIDER_SPECS.get(provider_id, PROVIDER_SPECS["openai_compatible"])


def serialize_provider_registry(
    translate_fn: Callable[[str], str],
) -> dict[str, list[dict[str, object]]]:
    """Serialize chat and embedding provider specs for frontend consumption."""

    def _entry(spec: ProviderSpec, kind: Literal["chat", "embeddings"]) -> dict[str, object]:
        return {
            "id": spec.id,
            "label": translate_fn(f"settings.provider.{spec.id}"),
            "adapter": spec.adapter,
            "default_base_url": spec.default_base_url,
            "auth_scheme": spec.auth_scheme,
            "api_key_optional": spec.api_key_optional,
            "supports_chat": spec.supports_chat,
            "supports_embeddings": spec.supports_embeddings,
            "supports_model_listing": spec.supports_model_listing,
            "public_model_catalog": spec.public_model_catalog,
            "supports_free_filter": spec.supports_free_filter,
            "model_placeholder": (
                spec.chat_model_placeholder if kind == "chat" else spec.embedding_model_placeholder
            ),
        }

    return {
        "chat": [_entry(PROVIDER_SPECS[pid], "chat") for pid in CHAT_PROVIDER_IDS],
        "embeddings": [_entry(PROVIDER_SPECS[pid], "embeddings") for pid in EMBEDDING_PROVIDER_IDS],
    }
