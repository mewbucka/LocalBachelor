"""Embedding provider protocol and OpenAI-compatible adapter tests (roadmap 2.4)."""

from __future__ import annotations

import asyncio
import json
import math

import httpx
import pytest

from app.providers.embeddings import (
    EmbeddingFingerprint,
    EmbeddingProvider,
    EmbeddingProviderError,
    OpenAICompatibleEmbeddingProvider,
    l2_normalize,
)


def _run(coro):
    return asyncio.run(coro)


# -- protocol, fingerprint, L2 normalization, tokens -------------------------


def test_protocol_conformance_and_fingerprint():
    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        "bge-m3.gguf",
        dim=1024,
        prefix_query="query: ",
        prefix_passage="passage: ",
    )
    assert isinstance(provider, EmbeddingProvider)
    assert provider.model_id == "bge-m3.gguf"
    assert provider.dim == 1024
    assert provider.normalize == "l2"
    assert provider.prefix_query == "query: "
    assert provider.prefix_passage == "passage: "
    assert provider.fingerprint == EmbeddingFingerprint(
        model_id="bge-m3.gguf",
        dim=1024,
        normalize="l2",
        prefix_query="query: ",
        prefix_passage="passage: ",
    )


def test_fingerprint_incompatibility_rules():
    base = EmbeddingFingerprint("m1", 768, "l2", "q: ", "p: ")
    assert base.is_compatible(EmbeddingFingerprint("m1", 768, "l2", "q: ", "p: "))
    assert not base.is_compatible(EmbeddingFingerprint("m2", 768, "l2", "q: ", "p: "))
    assert not base.is_compatible(EmbeddingFingerprint("m1", 1024, "l2", "q: ", "p: "))
    assert not base.is_compatible(EmbeddingFingerprint("m1", 768, "none", "q: ", "p: "))
    assert not base.is_compatible(EmbeddingFingerprint("m1", 768, "l2", "", "p: "))
    assert not base.is_compatible(EmbeddingFingerprint("m1", 768, "l2", "q: ", ""))


def test_l2_normalize_unit_norm_and_guards():
    vec = l2_normalize([3.0, 4.0])
    assert math.isclose(vec[0], 0.6, rel_tol=1e-9)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-9)
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-9)

    for bad in ([], [0.0, 0.0], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(EmbeddingProviderError) as exc_info:
            l2_normalize(bad)
        assert exc_info.value.code == "invalid_response"


def test_estimate_tokens_uses_cyrillic_safe_fallback():
    provider = OpenAICompatibleEmbeddingProvider("http://127.0.0.1:8081/v1", "emb")
    assert provider.estimate_tokens("") == 0
    uk = "Методика обліку бурого ведмедя"
    assert provider.estimate_tokens(uk) == (len(uk) + 1) // 2


def test_constructor_bounds():
    with pytest.raises(ValueError):
        OpenAICompatibleEmbeddingProvider("http://127.0.0.1:8081/v1", "emb", dim=-1)
    with pytest.raises(ValueError):
        OpenAICompatibleEmbeddingProvider("http://127.0.0.1:8081/v1", "emb", batch_size=0)


# -- prefixes, batching, ordering, normalization -----------------------------


def test_embed_prefixes_batching_reordering_and_l2_normalization():
    requests_seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:8081/v1/embeddings"
        assert request.headers.get("authorization") is None
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        batch = body["input"]
        # Return items in REVERSE index order to verify reordering by `index`.
        data = [
            {"index": i, "embedding": [float(i + 1) * 3.0, float(i + 1) * 4.0]}
            for i in reversed(range(len(batch)))
        ]
        return httpx.Response(200, json={"data": data})

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1/",
        "emb.gguf",
        dim=2,
        prefix_query="query: ",
        prefix_passage="passage: ",
        batch_size=2,
        transport=httpx.MockTransport(handler),
    )

    passage_vecs = _run(provider.embed(["one", "two", "three"], kind="passage"))
    assert len(requests_seen) == 2
    assert requests_seen[0] == {"model": "emb.gguf", "input": ["passage: one", "passage: two"]}
    assert requests_seen[1] == {"model": "emb.gguf", "input": ["passage: three"]}
    assert len(passage_vecs) == 3
    for vec in passage_vecs:
        assert len(vec) == 2
        assert math.isclose(math.sqrt(vec[0] ** 2 + vec[1] ** 2), 1.0, rel_tol=1e-9)
        assert math.isclose(vec[0], 0.6, rel_tol=1e-9)
        assert math.isclose(vec[1], 0.8, rel_tol=1e-9)

    query_vecs = _run(provider.embed(["what?"], kind="query"))
    assert len(query_vecs) == 1
    assert requests_seen[2] == {"model": "emb.gguf", "input": ["query: what?"]}


def test_embed_empty_input_returns_empty_without_http():
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP must not be called for empty input")

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1", "emb", transport=httpx.MockTransport(handler)
    )
    assert _run(provider.embed([], kind="passage")) == []


def test_embed_sends_bearer_token_when_api_key_set():
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    provider = OpenAICompatibleEmbeddingProvider(
        "https://api.example/v1",
        "emb",
        api_key="sk-emb",
        transport=httpx.MockTransport(handler),
    )
    vecs = _run(provider.embed(["hello"], kind="query"))
    assert seen_auth == ["Bearer sk-emb"]
    assert vecs == [[1.0, 0.0]]
    assert provider.dim == 2


# -- dim check & error handling ----------------------------------------------


def test_embed_dim_mismatch_raises():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        "emb",
        dim=4,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingProviderError) as exc_info:
        _run(provider.embed(["hello"], kind="query"))
    assert exc_info.value.code == "dim_mismatch"
    assert exc_info.value.expected_dim == 4
    assert exc_info.value.actual_dim == 3


def test_embed_auto_detect_dim_enforces_consistency_across_items():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [1.0, 2.0]},
                    {"index": 1, "embedding": [1.0, 2.0, 3.0]},
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        "emb",
        dim=0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(EmbeddingProviderError) as exc_info:
        _run(provider.embed(["a", "b"], kind="passage"))
    assert exc_info.value.code == "dim_mismatch"


def test_embed_http_auth_timeout_and_malformed_errors():
    def auth_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "unauthorized"}})

    def http_500_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "oom"}})

    def bad_json_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    def wrong_count_handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    def timeout_handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=r)

    def connect_handler(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    for handler, expected_code in (
        (auth_handler, "auth_error"),
        (http_500_handler, "http_error"),
        (bad_json_handler, "invalid_response"),
        (wrong_count_handler, "invalid_response"),
        (timeout_handler, "timeout"),
        (connect_handler, "connection_error"),
    ):
        provider = OpenAICompatibleEmbeddingProvider(
            "http://127.0.0.1:8081/v1", "emb", transport=httpx.MockTransport(handler)
        )
        with pytest.raises(EmbeddingProviderError) as exc_info:
            _run(provider.embed(["x"], kind="query"))
        assert exc_info.value.code == expected_code


# -- test_connection ---------------------------------------------------------


def test_connection_auto_detects_dim_and_reports_ok():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5, 0.5, 0.5, 0.5]}]})

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        "emb.gguf",
        dim=0,
        transport=httpx.MockTransport(handler),
    )
    status = _run(provider.test_connection())
    assert status.ok is True
    assert status.dim == 4
    assert provider.dim == 4
    assert "dim=4" in status.detail


def test_connection_reports_dim_mismatch():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    provider = OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        "emb.gguf",
        dim=768,
        transport=httpx.MockTransport(handler),
    )
    status = _run(provider.test_connection())
    assert status.ok is False
    assert status.error == "dim_mismatch"
    assert status.dim == 2


def test_connection_not_configured():
    assert _run(OpenAICompatibleEmbeddingProvider("", "emb").test_connection()).error == (
        "not_configured"
    )
    empty_models = httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": []}))
    assert (
        _run(
            OpenAICompatibleEmbeddingProvider(
                "http://127.0.0.1:8081/v1", "", transport=empty_models
            ).test_connection()
        ).error
        == "not_configured"
    )


def test_connection_auto_discovers_model_and_dim_with_schemeless_url():
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200, json={"data": [{"id": "bge-m3.gguf"}, {"id": "nomic-embed.gguf"}]}
            )
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "bge-m3.gguf"
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [0.5, 0.5, 0.5, 0.5]}]}
        )

    provider = OpenAICompatibleEmbeddingProvider(
        "192.168.1.100:8081/v1", "", dim=0, transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert seen == [
        ("GET", "http://192.168.1.100:8081/v1/models"),
        ("POST", "http://192.168.1.100:8081/v1/embeddings"),
    ]
    assert status.ok is True
    assert status.model_id == "bge-m3.gguf"
    assert status.dim == 4
    assert status.models == ("bge-m3.gguf", "nomic-embed.gguf")
