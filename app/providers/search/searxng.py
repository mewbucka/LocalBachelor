"""SearXNG JSON search adapter (architecture §4; roadmap 2.5)."""

from __future__ import annotations

import httpx

from app.providers.common import ConnectionStatus, normalize_base_url
from app.providers.search.base import SearchResult, infer_doc_type

_DEFAULT_TIMEOUT = 15.0
_USER_AGENT = "LocalBachelor/0.1"


def _normalize_base_url(base_url: str) -> str:
    return normalize_base_url(base_url)


class SearXNGSearchProvider:
    """Self-hosted or public SearXNG ``/search?format=json`` adapter."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = _normalize_base_url(base_url)
        self._timeout = timeout
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return "searxng"

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout, connect=min(self._timeout, 10.0)),
            transport=self._transport,
            follow_redirects=True,
        )

    async def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        if max_results < 1:
            raise ValueError("max_results must be >= 1")
        if not self._base_url:
            return [
                SearchResult.make_error(
                    self.provider_name, "not_configured", "SearXNG URL is required"
                )
            ]
        cleaned = query.strip()
        if not cleaned:
            return []

        url = f"{self._base_url}/search"
        headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
        params = {"q": cleaned, "format": "json"}

        try:
            async with self._make_client() as client:
                response = await client.get(url, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            return [SearchResult.make_error(self.provider_name, "timeout", str(exc))]
        except httpx.HTTPError as exc:
            return [SearchResult.make_error(self.provider_name, "connection_error", str(exc))]

        if response.status_code == 403:
            return [
                SearchResult.make_error(
                    self.provider_name,
                    "blocked",
                    "HTTP 403 (JSON API disabled or blocked by instance)",
                )
            ]
        if response.status_code == 429:
            return [
                SearchResult.make_error(
                    self.provider_name, "rate_limited", "HTTP 429 (rate limited)"
                )
            ]
        if response.status_code >= 400:
            return [
                SearchResult.make_error(
                    self.provider_name,
                    "provider_error",
                    f"HTTP {response.status_code}",
                )
            ]

        try:
            payload = response.json()
        except ValueError as exc:
            return [
                SearchResult.make_error(
                    self.provider_name, "invalid_response", f"Invalid JSON: {exc}"
                )
            ]

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            return [
                SearchResult.make_error(
                    self.provider_name,
                    "invalid_response",
                    "Missing 'results' list in SearXNG response",
                )
            ]

        results: list[SearchResult] = []
        for item in payload["results"]:
            if len(results) >= max_results:
                break
            if not isinstance(item, dict):
                continue
            raw_url = item.get("url")
            if not isinstance(raw_url, str) or not raw_url.strip():
                continue
            item_url = raw_url.strip()
            raw_title = item.get("title")
            title = (
                raw_title.strip()
                if isinstance(raw_title, str) and raw_title.strip()
                else item_url
            )
            raw_snippet = item.get("content") or item.get("snippet") or ""
            snippet = raw_snippet.strip() if isinstance(raw_snippet, str) else ""
            raw_pub = item.get("publishedDate") or item.get("pubdate")
            published_at = raw_pub.strip() if isinstance(raw_pub, str) and raw_pub.strip() else None
            raw_mime = item.get("mimetype")
            mimetype = raw_mime if isinstance(raw_mime, str) else None
            results.append(
                SearchResult(
                    provider=self.provider_name,
                    title=title,
                    url=item_url,
                    snippet=snippet,
                    published_at=published_at,
                    doc_type=infer_doc_type(item_url, mimetype=mimetype),
                    error=None,
                )
            )
        return results

    async def test_connection(self) -> ConnectionStatus:
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="searxng_url is required"
            )
        results = await self.search("test", max_results=1)
        if results and results[0].error is not None:
            return ConnectionStatus(
                ok=False, error=results[0].error, detail=results[0].snippet
            )
        return ConnectionStatus(ok=True, detail="ok")
