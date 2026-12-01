"""Chat provider protocol and OpenAI-compatible adapter tests (roadmap 2.3)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.providers.chat import (
    ChatMessage,
    ChatParams,
    ChatProvider,
    ChatProviderError,
    OpenAICompatibleChatProvider,
    StreamEvent,
)
from app.providers.common import (
    CHARS_PER_TOKEN_FALLBACK,
    estimate_tokens_fallback,
    normalize_base_url,
)


def _run(coro):
    return asyncio.run(coro)


async def _collect(provider: OpenAICompatibleChatProvider, messages, params=None):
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


# -- protocol & token estimation (Open Decision #2) --------------------------


def test_protocol_conformance():
    provider = OpenAICompatibleChatProvider("http://127.0.0.1:8080/v1", "qwen-27b")
    assert isinstance(provider, ChatProvider)
    assert provider.model_id == "qwen-27b"
    assert provider.version is None


def test_estimate_tokens_fallback_is_cyrillic_safe():
    assert CHARS_PER_TOKEN_FALLBACK == 2.0
    assert estimate_tokens_fallback("") == 0
    assert estimate_tokens_fallback("a") == 1
    assert estimate_tokens_fallback("ab") == 1
    assert estimate_tokens_fallback("abc") == 2

    uk_text = "Карпатський бурий ведмідь перебуває під охороною."
    provider = OpenAICompatibleChatProvider("http://127.0.0.1:8080/v1", "qwen-27b")
    estimate = provider.estimate_tokens(uk_text)
    # Must be strictly more conservative than the naive 4 chars/token heuristic.
    assert estimate == (len(uk_text) + 1) // 2
    assert estimate > len(uk_text) // 4


# -- SSE streaming -----------------------------------------------------------


def test_stream_happy_path_keyless_and_sse_parsing():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _sse_response(
            ": keep-alive",
            "",
            "data: "
            + json.dumps(
                {
                    "model": "qwen-27b-q4",
                    "system_fingerprint": "fp-123",
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
            ),
            "data: "
            + json.dumps(
                {
                    "model": "qwen-27b-q4",
                    "choices": [
                        {"index": 0, "delta": {"content": "Привіт"}, "finish_reason": None}
                    ],
                }
            ),
            "data:"
            + json.dumps(
                {
                    "model": "qwen-27b-q4",
                    "choices": [
                        {"index": 0, "delta": {"content": ", світе!"}, "finish_reason": None}
                    ],
                }
            ),
            "data: "
            + json.dumps(
                {
                    "model": "qwen-27b-q4",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                }
            ),
            "data: [DONE]",
        )

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1/",
        "qwen-27b",
        transport=httpx.MockTransport(handler),
    )
    events = _run(
        _collect(
            provider,
            [
                ChatMessage(role="system", content="Ground strictly."),
                ChatMessage(role="user", content="Привіт"),
            ],
            ChatParams(temperature=0.2, max_tokens=128, top_p=0.9, stop=("END",)),
        )
    )

    assert captured["method"] == "POST"
    assert captured["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert captured["auth"] is None
    assert captured["body"] == {
        "model": "qwen-27b",
        "messages": [
            {"role": "system", "content": "Ground strictly."},
            {"role": "user", "content": "Привіт"},
        ],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 128,
        "top_p": 0.9,
        "stop": ["END"],
    }

    assert [e.delta for e in events if e.type == "token"] == ["Привіт", ", світе!"]
    assert events[-1] == StreamEvent(
        type="finish",
        finish_reason="stop",
        model_version="fp-123",
        prompt_tokens=12,
        completion_tokens=5,
    )
    assert provider.version == "fp-123"


def test_stream_sends_bearer_token_when_api_key_set():
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "model": "gpt-compat",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                }
            ),
            "data: [DONE]",
        )

    provider = OpenAICompatibleChatProvider(
        "https://api.example/v1",
        "gpt-compat",
        api_key="sk-secret-key",
        transport=httpx.MockTransport(handler),
    )
    events = _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert seen_auth == ["Bearer sk-secret-key"]
    assert provider.version == "gpt-compat"
    assert events[0].delta == "ok"


def test_stream_emits_reasoning_content_events():
    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "model": "qwen3-think",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"reasoning_content": "Let me check [S1]."},
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            "data: "
            + json.dumps(
                {
                    "model": "qwen3-think",
                    "choices": [
                        {"index": 0, "delta": {"content": "Answer."}, "finish_reason": "stop"}
                    ],
                }
            ),
            "data: [DONE]",
        )

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1",
        "qwen3-think",
        transport=httpx.MockTransport(handler),
    )
    events = _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert [(e.type, e.delta) for e in events if e.type != "finish"] == [
        ("reasoning", "Let me check [S1]."),
        ("token", "Answer."),
    ]


# -- stream error / timeout paths --------------------------------------------


def test_stream_not_configured_raises():
    provider = OpenAICompatibleChatProvider("", "model")
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "not_configured"

    provider_no_model = OpenAICompatibleChatProvider("http://127.0.0.1:8080/v1", "")
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider_no_model, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "not_configured"


@pytest.mark.parametrize("status_code", [401, 403])
def test_stream_auth_error(status_code: int):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": {"message": "Invalid API key"}})

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "auth_error"
    assert exc_info.value.status_code == status_code
    assert "Invalid API key" in exc_info.value.message


def test_stream_http_500_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "Backend overloaded"}})

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "http_error"
    assert exc_info.value.status_code == 500
    assert "Backend overloaded" in exc_info.value.message


def test_stream_embedded_sse_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse_response('data: {"error": {"message": "context exceeded"}}')

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "provider_error"
    assert "context exceeded" in exc_info.value.message


def test_stream_malformed_json_raises_invalid_stream():
    def handler(_request: httpx.Request) -> httpx.Response:
        return _sse_response("data: {not-valid-json")

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "invalid_stream"


def test_stream_timeout_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "timeout"


def test_stream_connection_error_raises():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ChatProviderError) as exc_info:
        _run(_collect(provider, [ChatMessage(role="user", content="hi")]))
    assert exc_info.value.code == "connection_error"


# -- test_connection ---------------------------------------------------------


def test_normalize_base_url():
    assert normalize_base_url("") == ""
    assert normalize_base_url("   ") == ""
    assert normalize_base_url("192.168.1.100:8080/v1/") == "http://192.168.1.100:8080/v1"
    assert normalize_base_url("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080/v1"
    assert normalize_base_url("https://api.example.com/v1") == "https://api.example.com/v1"


def test_connection_not_configured():
    assert _run(OpenAICompatibleChatProvider("", "m").test_connection()).error == "not_configured"

    empty_models = httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []}))
    assert (
        _run(
            OpenAICompatibleChatProvider(
                "http://127.0.0.1:8080/v1", "", transport=empty_models
            ).test_connection()
        ).error
        == "not_configured"
    )

    no_models_endpoint = httpx.MockTransport(lambda _r: httpx.Response(404))
    assert (
        _run(
            OpenAICompatibleChatProvider(
                "http://127.0.0.1:8080/v1", "", transport=no_models_endpoint
            ).test_connection()
        ).error
        == "not_configured"
    )


def test_connection_auto_discovers_models_and_normalizes_schemeless_url():
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"data": [{"id": "qwen-27b.gguf"}, {"id": "llama-8b.gguf"}]},
        )

    provider = OpenAICompatibleChatProvider(
        "192.168.1.100:8080/v1/", "", transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert seen_urls == ["http://192.168.1.100:8080/v1/models"]
    assert status.ok is True
    assert status.model_id == "qwen-27b.gguf"
    assert status.models == ("qwen-27b.gguf", "llama-8b.gguf")


def test_connection_models_ok():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://127.0.0.1:8080/v1/models"
        return httpx.Response(200, json={"data": [{"id": "qwen-27b"}]})

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "qwen-27b", transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert status.ok is True
    assert status.model_id == "qwen-27b"


def test_connection_model_not_found():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "other-model"}]})

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "qwen-27b", transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert status.ok is False
    assert status.error == "model_not_found"
    assert "other-model" in status.detail


def test_connection_falls_back_to_stream_probe_on_404():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path.endswith("/models"):
            return httpx.Response(404)
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "model": "qwen-27b",
                    "choices": [{"index": 0, "delta": {"content": "."}, "finish_reason": "stop"}],
                }
            ),
            "data: [DONE]",
        )

    provider = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "qwen-27b", transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert status.ok is True
    assert calls == ["GET /v1/models", "POST /v1/chat/completions"]


def test_connection_auth_timeout_and_connect_errors():
    def auth_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    for handler, expected_error in (
        (auth_handler, "auth_error"),
        (timeout_handler, "timeout"),
        (connect_handler, "connection_error"),
    ):
        provider = OpenAICompatibleChatProvider(
            "http://127.0.0.1:8080/v1", "m", transport=httpx.MockTransport(handler)
        )
        status = _run(provider.test_connection())
        assert status.ok is False
        assert status.error == expected_error
