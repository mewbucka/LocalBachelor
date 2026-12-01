"""Tests for provider registry, Anthropic, Google Gemini, OpenRouter, and model catalog APIs."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.main import create_app
from app.models import Base
from app.providers.chat import (
    AnthropicChatProvider,
    ChatMessage,
    ChatParams,
    ChatProvider,
    ChatProviderError,
    GoogleGeminiChatProvider,
    OpenAICompatibleChatProvider,
    StreamEvent,
)
from app.providers.common import parse_openai_model_items
from app.providers.embeddings import (
    EmbeddingProvider,
    EmbeddingProviderError,
    GoogleGeminiEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from app.providers.factory import build_chat_provider, build_embedding_provider
from app.providers.registry import (
    ANTHROPIC_FALLBACK_MODELS,
    CHAT_PROVIDER_IDS,
    EMBEDDING_PROVIDER_IDS,
    PROVIDER_SPECS,
    get_provider_spec,
)
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _run(coro):
    return asyncio.run(coro)


async def _collect(provider: ChatProvider, messages, params=None) -> list[StreamEvent]:
    events: list[StreamEvent] = []
    async for event in provider.stream(messages, params):
        events.append(event)
    return events


def _sse_response(*lines: str, status_code: int = 200) -> httpx.Response:
    body = ("\n".join(lines) + "\n").encode("utf-8")
    return httpx.Response(
        status_code,
        headers={"content-type": "text/event-stream"},
        content=body,
    )


# -- Provider registry & factory mapping -------------------------------------


def test_provider_registry_lists_all_chat_and_embedding_providers():
    assert CHAT_PROVIDER_IDS == (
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
    assert EMBEDDING_PROVIDER_IDS == (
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

    for pid in CHAT_PROVIDER_IDS:
        assert PROVIDER_SPECS[pid].supports_chat is True
    for pid in EMBEDDING_PROVIDER_IDS:
        assert PROVIDER_SPECS[pid].supports_embeddings is True

    # Chat-only providers must not appear in embeddings list.
    for chat_only in ("anthropic", "deepseek", "kimi", "xai", "groq"):
        assert PROVIDER_SPECS[chat_only].supports_embeddings is False
        assert chat_only not in EMBEDDING_PROVIDER_IDS

    # Embedding-only providers must not appear in chat list.
    for emb_only in ("voyage", "cohere", "jina"):
        assert PROVIDER_SPECS[emb_only].supports_chat is False
        assert emb_only not in CHAT_PROVIDER_IDS

    assert PROVIDER_SPECS["openai"].default_base_url == "https://api.openai.com/v1"
    assert PROVIDER_SPECS["anthropic"].default_base_url == "https://api.anthropic.com/v1"
    assert (
        PROVIDER_SPECS["google"].default_base_url
        == "https://generativelanguage.googleapis.com/v1beta"
    )
    assert PROVIDER_SPECS["openrouter"].default_base_url == "https://openrouter.ai/api/v1"
    assert PROVIDER_SPECS["openrouter"].chat_models_path == "/models"
    assert PROVIDER_SPECS["openrouter"].embedding_models_path == "/embeddings/models"
    assert PROVIDER_SPECS["deepseek"].default_base_url == "https://api.deepseek.com/v1"
    assert (
        PROVIDER_SPECS["qwen"].default_base_url
        == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
    )
    assert PROVIDER_SPECS["kimi"].default_base_url == "https://api.moonshot.ai/v1"
    assert PROVIDER_SPECS["glm"].default_base_url == "https://api.z.ai/api/paas/v4"
    assert PROVIDER_SPECS["mistral"].default_base_url == "https://api.mistral.ai/v1"
    assert PROVIDER_SPECS["xai"].default_base_url == "https://api.x.ai/v1"
    assert PROVIDER_SPECS["groq"].default_base_url == "https://api.groq.com/openai/v1"
    assert PROVIDER_SPECS["ollama"].default_base_url == "http://localhost:11434/v1"
    assert PROVIDER_SPECS["voyage"].default_base_url == "https://api.voyageai.com/v1"
    assert PROVIDER_SPECS["cohere"].default_base_url == "https://api.cohere.ai/compatibility/v1"
    assert PROVIDER_SPECS["jina"].default_base_url == "https://api.jina.ai/v1"

    assert get_provider_spec("unknown_id").id == "openai_compatible"


def test_factory_dispatches_adapters_and_default_urls():
    # Legacy/default config with no chat_provider key falls back to openai_compatible.
    legacy = build_chat_provider(
        {"chat_base_url": "http://127.0.0.1:8080/v1", "chat_model_id": "local.gguf"}
    )
    assert isinstance(legacy, OpenAICompatibleChatProvider)

    anthropic = build_chat_provider(
        {"chat_provider": "anthropic", "chat_model_id": "claude-sonnet-4-5", "chat_api_key": "k"}
    )
    assert isinstance(anthropic, AnthropicChatProvider)
    assert isinstance(anthropic, ChatProvider)

    google_chat = build_chat_provider(
        {"chat_provider": "google", "chat_model_id": "gemini-2.5-flash", "chat_api_key": "g"}
    )
    assert isinstance(google_chat, GoogleGeminiChatProvider)
    assert isinstance(google_chat, ChatProvider)

    google_emb = build_embedding_provider(
        {
            "embedding_provider": "google",
            "embedding_model_id": "text-embedding-004",
            "embedding_api_key": "g",
        }
    )
    assert isinstance(google_emb, GoogleGeminiEmbeddingProvider)
    assert isinstance(google_emb, EmbeddingProvider)

    openrouter_emb = build_embedding_provider(
        {
            "embedding_provider": "openrouter",
            "embedding_model_id": "openai/text-embedding-3-small",
            "embedding_api_key": "or-key",
        }
    )
    assert isinstance(openrouter_emb, OpenAICompatibleEmbeddingProvider)


# -- OpenRouter headers, split endpoints, and metadata parsing ---------------


def test_openrouter_chat_sends_referer_and_title_headers():
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update({k.lower(): v for k, v in request.headers.items()})
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "model": "deepseek/deepseek-chat:free",
                    "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "stop"}],
                }
            ),
            "data: [DONE]",
        )

    provider = build_chat_provider(
        {
            "chat_provider": "openrouter",
            "chat_model_id": "deepseek/deepseek-chat:free",
            "chat_api_key": "sk-or-test",
        },
        transport=httpx.MockTransport(handler),
    )
    events = _run(_collect(provider, [ChatMessage(role="user", content="hello")]))
    assert [e.delta for e in events if e.type == "token"] == ["Hi"]
    assert seen_headers["authorization"] == "Bearer sk-or-test"
    assert seen_headers["x-title"] == "LocalBachelor"
    assert seen_headers["http-referer"]


def test_openrouter_models_endpoints_and_metadata_parsing():
    seen_urls: list[str] = []
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        seen_headers.append({k.lower(): v for k, v in request.headers.items()})
        if request.url.path.endswith("/embeddings/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "openai/text-embedding-3-small",
                            "name": "OpenAI: Text Embedding 3 Small",
                            "context_length": 8192,
                            "pricing": {"prompt": "0.00000002"},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "openai/gpt-4o-mini",
                        "name": "OpenAI: GPT-4o Mini",
                        "context_length": 128000,
                        "pricing": {"prompt": "0.00000015", "completion": "0.0000006"},
                    },
                    {
                        "id": "deepseek/deepseek-chat:free",
                        "name": "DeepSeek Chat (free)",
                        "context_length": 64000,
                        "pricing": {"prompt": "0", "completion": "0"},
                    },
                ]
            },
        )

    # Works even without an API key (public OpenRouter catalog).
    chat_provider = build_chat_provider(
        {"chat_provider": "openrouter"},
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(chat_provider, OpenAICompatibleChatProvider)
    chat_res = _run(chat_provider.list_models())
    assert chat_res.ok is True
    assert len(chat_res.models) == 2
    assert chat_res.models[0].id == "openai/gpt-4o-mini"
    assert chat_res.models[0].context_length == 128000
    assert chat_res.models[0].prompt_price_per_m == pytest.approx(0.15)
    assert chat_res.models[0].completion_price_per_m == pytest.approx(0.6)
    assert chat_res.models[0].is_free is False
    assert chat_res.models[1].is_free is True

    emb_provider = build_embedding_provider(
        {"embedding_provider": "openrouter"},
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(emb_provider, OpenAICompatibleEmbeddingProvider)
    emb_res = _run(emb_provider.list_models())
    assert emb_res.ok is True
    assert [m.id for m in emb_res.models] == ["openai/text-embedding-3-small"]
    assert emb_res.models[0].prompt_price_per_m == pytest.approx(0.02)

    assert seen_urls == [
        "https://openrouter.ai/api/v1/models",
        "https://openrouter.ai/api/v1/embeddings/models",
    ]
    assert all(h["x-title"] == "LocalBachelor" for h in seen_headers)


def test_parse_openai_model_items_free_suffix_and_negative_router_price():
    items = parse_openai_model_items(
        {
            "data": [
                {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
                {"id": "vendor/model:free"},
            ]
        }
    )
    assert items[0].prompt_price_per_m is None
    assert items[0].is_free is False
    assert items[1].is_free is True


# -- Anthropic native adapter ------------------------------------------------


def test_anthropic_stream_hoists_system_and_parses_thinking_and_text_deltas():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["api_key"] = request.headers.get("x-api-key")
        captured["version"] = request.headers.get("anthropic-version")
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _sse_response(
            "event: message_start",
            "data: "
            + json.dumps(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "model": "claude-sonnet-4-5-20250929",
                        "usage": {"input_tokens": 25},
                    },
                }
            ),
            "",
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "Checking [S1]..."},
                }
            ),
            "",
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "Відповідь"},
                }
            ),
            "",
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": " готова."},
                }
            ),
            "",
            "event: message_delta",
            "data: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 14},
                }
            ),
            "",
            "event: message_stop",
            'data: {"type": "message_stop"}',
        )

    provider = AnthropicChatProvider(
        "https://api.anthropic.com/v1",
        "claude-sonnet-4-5",
        api_key="sk-ant-test",
        transport=httpx.MockTransport(handler),
    )
    events = _run(
        _collect(
            provider,
            [
                ChatMessage(role="system", content="Stay grounded."),
                ChatMessage(role="user", content="Привіт"),
            ],
            ChatParams(temperature=0.3, max_tokens=512, stop=("STOP",)),
        )
    )

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["api_key"] == "sk-ant-test"
    assert captured["version"] == "2023-06-01"
    assert captured["auth"] is None
    assert captured["body"] == {
        "model": "claude-sonnet-4-5",
        "max_tokens": 512,
        "system": "Stay grounded.",
        "messages": [{"role": "user", "content": "Привіт"}],
        "stream": True,
        "temperature": 0.3,
        "stop_sequences": ["STOP"],
    }

    assert [(e.type, e.delta) for e in events if e.type != "finish"] == [
        ("reasoning", "Checking [S1]..."),
        ("token", "Відповідь"),
        ("token", " готова."),
    ]
    assert events[-1] == StreamEvent(
        type="finish",
        finish_reason="stop",
        model_version="claude-sonnet-4-5-20250929",
        prompt_tokens=25,
        completion_tokens=14,
    )


def test_anthropic_list_models_live_and_fallback():
    def live_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        assert request.headers.get("x-api-key") == "sk-ant-live"
        assert request.headers.get("anthropic-version") == "2023-06-01"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "claude-sonnet-4-5", "display_name": "Claude Sonnet 4.5"},
                    {"id": "claude-haiku-4-5", "display_name": "Claude Haiku 4.5"},
                ]
            },
        )

    live = AnthropicChatProvider(
        "https://api.anthropic.com/v1",
        "",
        api_key="sk-ant-live",
        transport=httpx.MockTransport(live_handler),
    )
    res_live = _run(live.list_models())
    assert res_live.ok is True
    assert res_live.is_fallback is False
    assert [m.id for m in res_live.models] == ["claude-sonnet-4-5", "claude-haiku-4-5"]

    # Missing key or 401/404 gracefully falls back to curated Claude models.
    no_key = AnthropicChatProvider("https://api.anthropic.com/v1", "", api_key=None)
    res_no_key = _run(no_key.list_models())
    assert res_no_key.ok is True
    assert res_no_key.is_fallback is True
    assert res_no_key.models == ANTHROPIC_FALLBACK_MODELS

    err_401 = AnthropicChatProvider(
        "https://api.anthropic.com/v1",
        "",
        api_key="bad",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})
        ),
    )
    res_401 = _run(err_401.list_models())
    assert res_401.ok is True
    assert res_401.is_fallback is True
    assert len(res_401.models) == len(ANTHROPIC_FALLBACK_MODELS)


def test_anthropic_test_connection_ok_and_errors():
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path.endswith("/messages")
        assert request.headers.get("x-api-key") == "sk-ant"
        body = json.loads(request.content.decode("utf-8"))
        assert body["max_tokens"] == 1
        return httpx.Response(200, json={"id": "msg_1", "model": "claude-sonnet-4-5-20250929"})

    ok_status = _run(
        AnthropicChatProvider(
            "https://api.anthropic.com/v1",
            "claude-sonnet-4-5",
            api_key="sk-ant",
            transport=httpx.MockTransport(ok_handler),
        ).test_connection()
    )
    assert ok_status.ok is True
    assert ok_status.version == "claude-sonnet-4-5-20250929"

    auth_status = _run(
        AnthropicChatProvider(
            "https://api.anthropic.com/v1",
            "claude-sonnet-4-5",
            api_key="bad",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    401, json={"error": {"type": "authentication_error", "message": "bad key"}}
                )
            ),
        ).test_connection()
    )
    assert auth_status.ok is False
    assert auth_status.error == "auth_error"

    not_found = _run(
        AnthropicChatProvider(
            "https://api.anthropic.com/v1",
            "claude-missing",
            api_key="sk-ant",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    404, json={"error": {"type": "not_found_error", "message": "model not found"}}
                )
            ),
        ).test_connection()
    )
    assert not_found.ok is False
    assert not_found.error == "model_not_found"


# -- Google Gemini native chat & embedding adapters --------------------------


def test_google_gemini_chat_stream_thinking_and_models_filter():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "goog-key"
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash",
                            "displayName": "Gemini 2.5 Flash",
                            "inputTokenLimit": 1048576,
                            "supportedGenerationMethods": ["generateContent", "countTokens"],
                        },
                        {
                            "name": "models/text-embedding-004",
                            "displayName": "Text Embedding 004",
                            "inputTokenLimit": 2048,
                            "supportedGenerationMethods": ["embedContent", "batchEmbedContents"],
                        },
                    ]
                },
            )
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "modelVersion": "gemini-2.5-flash-001",
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "Reasoning step.", "thought": True},
                                    {"text": "Final answer."},
                                ],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 7},
                }
            )
        )

    provider = GoogleGeminiChatProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash",
        api_key="goog-key",
        transport=httpx.MockTransport(handler),
    )

    listed = _run(provider.list_models())
    assert listed.ok is True
    assert [m.id for m in listed.models] == ["gemini-2.5-flash"]
    assert listed.models[0].context_length == 1048576

    events = _run(
        _collect(
            provider,
            [
                ChatMessage(role="system", content="Be concise."),
                ChatMessage(role="user", content="Hello"),
            ],
            ChatParams(temperature=0.2, max_tokens=100),
        )
    )
    assert "streamGenerateContent" in str(captured["url"])
    assert "alt=sse" in str(captured["url"])
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert body["generationConfig"]["thinkingConfig"] == {"includeThoughts": True}

    assert [(e.type, e.delta) for e in events if e.type != "finish"] == [
        ("reasoning", "Reasoning step."),
        ("token", "Final answer."),
    ]
    assert events[-1] == StreamEvent(
        type="finish",
        finish_reason="stop",
        model_version="gemini-2.5-flash-001",
        prompt_tokens=10,
        completion_tokens=7,
    )


def test_google_gemini_chat_invalid_key_maps_to_auth_error():
    provider = GoogleGeminiChatProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash",
        api_key="bad",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                400,
                json={
                    "error": {
                        "message": "API key not valid. Please pass a valid API key.",
                        "details": [{"reason": "API_KEY_INVALID"}],
                    }
                },
            )
        ),
    )
    status = _run(provider.test_connection())
    assert status.ok is False
    assert status.error == "auth_error"

    with pytest.raises(ChatProviderError) as exc:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc.value.code == "auth_error"


def test_google_gemini_embeddings_batch_filter_and_dim_check():
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == "goog-emb-key"
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/text-embedding-004",
                            "displayName": "Text Embedding 004",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [3.0, 4.0]} for _ in body["requests"]]},
        )

    provider = GoogleGeminiEmbeddingProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "text-embedding-004",
        api_key="goog-emb-key",
        transport=httpx.MockTransport(handler),
    )

    listed = _run(provider.list_models())
    assert listed.ok is True
    assert [m.id for m in listed.models] == ["text-embedding-004"]

    vecs = _run(provider.embed(["doc one", "doc two"], kind="passage"))
    assert len(vecs) == 2
    assert vecs[0] == pytest.approx([0.6, 0.8])
    assert seen_payloads[0]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"

    status = _run(provider.test_connection())
    assert status.ok is True
    assert status.dim == 2
    assert seen_payloads[1]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"

    mismatch_provider = GoogleGeminiEmbeddingProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "text-embedding-004",
        api_key="goog-emb-key",
        dim=768,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingProviderError) as exc:
        _run(mismatch_provider.embed(["hello"], kind="query"))
    assert exc.value.code == "dim_mismatch"


# -- Settings API endpoints & UI integration ---------------------------------


@pytest.fixture()
def app(config_file) -> FastAPI:
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    session = application.state.session_factory()
    repo = UserRepository(session, None)
    repo.create("admin", "admin-pass", role="admin")
    repo.create("alice", "alice-pass", role="user")
    repo.create("petr", "petr-pass", role="user", lang="uk")
    session.commit()
    session.close()
    return application


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def _login(client: TestClient, username: str, password: str) -> str:
    client.cookies.clear()
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return client.cookies[CSRF_COOKIE]


def test_api_provider_registry_and_models_endpoints(client, app):
    assert client.get("/api/settings/providers").status_code == 401

    # UK user gets localized registry.
    _login(client, "petr", "petr-pass")
    reg_uk = client.get("/api/settings/providers")
    assert reg_uk.status_code == 200
    reg_data = reg_uk.json()
    assert len(reg_data["chat"]) == 13
    assert len(reg_data["embeddings"]) == 11
    assert reg_data["chat"][0]["label"] == "OpenAI-сумісний (локальний / custom)"

    # EN user tests POST /api/settings/models/{kind} with unsaved form key & saved key.
    csrf = _login(client, "alice", "alice-pass")
    seen_requests: list[tuple[str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(
            (str(request.url), request.headers.get("authorization"), request.headers.get("x-title"))
        )
        if request.url.path.endswith("/embeddings/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "openai/text-embedding-3-small",
                            "name": "Text Embedding 3 Small",
                            "context_length": 8192,
                            "pricing": {"prompt": "0.00000002"},
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "deepseek/deepseek-chat:free",
                        "name": "DeepSeek Free",
                        "context_length": 64000,
                        "pricing": {"prompt": "0", "completion": "0"},
                    }
                ]
            },
        )

    app.state.provider_transport = httpx.MockTransport(handler)

    # OpenRouter chat catalog with unsaved key in payload.
    chat_models = client.post(
        "/api/settings/models/chat",
        json={
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_api_key": "sk-or-unsaved",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert chat_models.status_code == 200
    chat_body = chat_models.json()
    assert chat_body["ok"] is True
    assert chat_body["provider"] == "openrouter"
    assert chat_body["models"][0]["id"] == "deepseek/deepseek-chat:free"
    assert chat_body["models"][0]["is_free"] is True
    assert "sk-or-unsaved" not in chat_models.text

    # OpenRouter embeddings catalog queries /embeddings/models even keyless.
    emb_models = client.post(
        "/api/settings/models/embeddings",
        json={
            "embedding_provider": "openrouter",
            "embedding_base_url": "https://openrouter.ai/api/v1",
            "embedding_api_key": "",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert emb_models.status_code == 200
    emb_body = emb_models.json()
    assert emb_body["ok"] is True
    assert emb_body["models"][0]["id"] == "openai/text-embedding-3-small"
    assert seen_requests == [
        ("https://openrouter.ai/api/v1/models", "Bearer sk-or-unsaved", "LocalBachelor"),
        ("https://openrouter.ai/api/v1/embeddings/models", None, "LocalBachelor"),
    ]


def test_settings_page_renders_providers_picker_and_embedding_warning(client):
    _login(client, "petr", "petr-pass")
    html_uk = client.get("/settings").text
    assert 'id="setting-chat_provider"' in html_uk
    assert 'id="setting-embedding_provider"' in html_uk
    assert 'id="lb-model-picker"' in html_uk
    assert 'id="provider-registry"' in html_uk
    assert "Anthropic (Claude)" in html_uk
    assert "Google (Gemini)" in html_uk
    assert "OpenRouter" in html_uk
    assert "Voyage AI" in html_uk
    assert "Тільки безкоштовні" in html_uk
    assert "переіндексація" in html_uk

    _login(client, "alice", "alice-pass")
    html_en = client.get("/settings").text
    assert "Free only" in html_en
    assert "re-indexed" in html_en
