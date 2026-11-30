"""Search provider protocol, SearXNG, and DuckDuckGo adapter tests (roadmap 2.5)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from app.providers.search import (
    SEARCH_ERROR_REASONS,
    DuckDuckGoSearchProvider,
    SearchProvider,
    SearchResult,
    SearXNGSearchProvider,
    infer_doc_type,
)


def _run(coro):
    return asyncio.run(coro)


# -- locked schema & helpers -------------------------------------------------


def test_search_result_locked_schema():
    res = SearchResult(
        provider="searxng",
        title="Carpathian Bears",
        url="https://example.org/bears.pdf",
        snippet="Monitoring report",
        published_at="2025-04-01",
        doc_type="pdf",
    )
    assert set(res.to_dict()) == {
        "provider",
        "title",
        "url",
        "snippet",
        "published_at",
        "doc_type",
        "error",
    }
    assert res.error is None

    err = SearchResult.make_error("duckduckgo", "blocked", "captcha gate")
    assert err.error == "blocked"
    assert err.error in SEARCH_ERROR_REASONS
    assert err.provider == "duckduckgo"
    assert err.snippet == "captcha gate"


def test_infer_doc_type():
    assert infer_doc_type("https://example.org/paper.pdf") == "pdf"
    assert infer_doc_type("https://example.org/report.DOCX?dl=1") == "docx"
    assert infer_doc_type("https://example.org/readme.md") == "markdown"
    assert infer_doc_type("https://example.org/notes.txt") == "txt"
    assert infer_doc_type("https://example.org/article") == "html"
    assert infer_doc_type("https://example.org/download", mimetype="application/pdf") == "pdf"
    assert infer_doc_type("javascript:alert(1)") is None


def test_protocol_conformance():
    assert isinstance(SearXNGSearchProvider("http://127.0.0.1:8888"), SearchProvider)
    assert isinstance(DuckDuckGoSearchProvider(), SearchProvider)


# -- SearXNG -----------------------------------------------------------------


def test_searxng_happy_path_and_max_results():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["q"] = request.url.params.get("q")
        captured["format"] = request.url.params.get("format")
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Bear Population PDF",
                        "url": "https://example.org/report.pdf",
                        "content": "Annual census of brown bears.",
                        "publishedDate": "2024-11-10T00:00:00",
                    },
                    {
                        "title": "Ecology Overview",
                        "url": "https://example.org/ecology",
                        "content": "Habitat corridors.",
                    },
                    {
                        "title": "Extra Third",
                        "url": "https://example.org/third",
                        "content": "Should be truncated by max_results.",
                    },
                ]
            },
        )

    provider = SearXNGSearchProvider(
        "http://127.0.0.1:8888/", transport=httpx.MockTransport(handler)
    )
    results = _run(provider.search("brown bears", max_results=2))
    assert captured == {
        "method": "GET",
        "path": "/search",
        "q": "brown bears",
        "format": "json",
    }
    assert len(results) == 2
    assert results[0] == SearchResult(
        provider="searxng",
        title="Bear Population PDF",
        url="https://example.org/report.pdf",
        snippet="Annual census of brown bears.",
        published_at="2024-11-10T00:00:00",
        doc_type="pdf",
        error=None,
    )
    assert results[1].doc_type == "html"
    assert results[1].published_at is None


def test_searxng_empty_query_and_invalid_max_results():
    provider = SearXNGSearchProvider("http://127.0.0.1:8888")
    assert _run(provider.search("   ")) == []
    with pytest.raises(ValueError):
        _run(provider.search("bears", max_results=0))


def test_searxng_not_configured_returns_structured_error():
    provider = SearXNGSearchProvider("")
    results = _run(provider.search("bears"))
    assert len(results) == 1
    assert results[0].provider == "searxng"
    assert results[0].error == "not_configured"
    assert _run(provider.test_connection()).error == "not_configured"


def test_searxng_error_reasons():
    def blocked(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(403)

    def rate_limited(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    def server_err(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(502)

    def bad_json(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>not json</html>")

    def missing_results(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": "x"})

    def timeout(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=r)

    def connect(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    for handler, expected in (
        (blocked, "blocked"),
        (rate_limited, "rate_limited"),
        (server_err, "provider_error"),
        (bad_json, "invalid_response"),
        (missing_results, "invalid_response"),
        (timeout, "timeout"),
        (connect, "connection_error"),
    ):
        provider = SearXNGSearchProvider(
            "http://127.0.0.1:8888", transport=httpx.MockTransport(handler)
        )
        results = _run(provider.search("bears"))
        assert len(results) == 1
        assert results[0].error == expected
        status = _run(provider.test_connection())
        assert status.ok is False
        assert status.error == expected


def test_searxng_test_connection_ok():
    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"results": [{"title": "T", "url": "https://example.org", "content": "S"}]}
        )

    provider = SearXNGSearchProvider(
        "http://127.0.0.1:8888", transport=httpx.MockTransport(handler)
    )
    status = _run(provider.test_connection())
    assert status.ok is True


# -- DuckDuckGo (keyless) ----------------------------------------------------


_SAMPLE_DDG_HTML = """
<!doctype html>
<html>
<body>
  <div class="results">
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fstudy.pdf">
        Carpathian <b>Bear</b> Study
      </a>
      <a class="result__snippet">Detailed <b>monitoring</b> report from 2025.</a>
      <span class="result__timestamp">2025-03-15</span>
    </div>
    <div class="result">
      <a class="result__a" href="https://example.org/wiki/Ursus_arctos">Ursus arctos</a>
      <span class="result__snippet">General overview page.</span>
    </div>
    <div class="result">
      <a class="result__a" href="https://example.org/third">Third item</a>
      <span class="result__snippet">Truncated by max_results.</span>
    </div>
  </div>
</body>
</html>
"""


def test_duckduckgo_happy_path_parsing_and_unwrapping():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert b"q=carpathian+bear" in request.content
        return httpx.Response(200, text=_SAMPLE_DDG_HTML)

    provider = DuckDuckGoSearchProvider(transport=httpx.MockTransport(handler))
    results = _run(provider.search("carpathian bear", max_results=2))
    assert len(results) == 2
    assert results[0] == SearchResult(
        provider="duckduckgo",
        title="Carpathian Bear Study",
        url="https://example.org/study.pdf",
        snippet="Detailed monitoring report from 2025.",
        published_at="2025-03-15",
        doc_type="pdf",
        error=None,
    )
    assert results[1] == SearchResult(
        provider="duckduckgo",
        title="Ursus arctos",
        url="https://example.org/wiki/Ursus_arctos",
        snippet="General overview page.",
        published_at=None,
        doc_type="html",
        error=None,
    )


def test_duckduckgo_empty_query_and_invalid_max_results():
    provider = DuckDuckGoSearchProvider()
    assert _run(provider.search("   ")) == []
    with pytest.raises(ValueError):
        _run(provider.search("bears", max_results=0))


def test_duckduckgo_bot_gate_and_error_reasons():
    def http_202(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(202, text="<html>challenge</html>")

    def captcha_html(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text='<div class="anomaly-modal">Bots use DuckDuckGo too</div>'
        )

    def rate_limited(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    def server_err(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    def timeout(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=r)

    def connect(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=r)

    for handler, expected in (
        (http_202, "blocked"),
        (captcha_html, "blocked"),
        (rate_limited, "rate_limited"),
        (server_err, "provider_error"),
        (timeout, "timeout"),
        (connect, "connection_error"),
    ):
        provider = DuckDuckGoSearchProvider(transport=httpx.MockTransport(handler))
        results = _run(provider.search("bears"))
        assert len(results) == 1
        assert results[0].provider == "duckduckgo"
        assert results[0].error == expected
        status = _run(provider.test_connection())
        assert status.ok is False
        assert status.error == expected


def test_duckduckgo_test_connection_ok():
    def handler(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=_SAMPLE_DDG_HTML)

    provider = DuckDuckGoSearchProvider(transport=httpx.MockTransport(handler))
    status = _run(provider.test_connection())
    assert status.ok is True
