"""Keyless DuckDuckGo HTML search adapter (architecture §4; roadmap 2.5).

Uses DuckDuckGo's lightweight HTML endpoint with standard-library HTML parsing
(no API key, no extra dependencies). Anti-bot / challenge responses are never
bypassed — they are detected and surfaced as ``error="blocked"``.
"""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from app.providers.common import ConnectionStatus
from app.providers.search.base import SearchResult, infer_doc_type

_DEFAULT_ENDPOINT = "https://html.duckduckgo.com/html/"
_DEFAULT_TIMEOUT = 15.0
_USER_AGENT = "Mozilla/5.0 (compatible; LocalBachelor/0.1)"

# Substrings indicating a DuckDuckGo anti-bot / CAPTCHA gate (never bypassed).
_BOT_GATE_MARKERS = (
    "anomaly-modal",
    "bots use duckduckgo too",
    "please complete the following challenge",
    "challenge-form",
)


def _unwrap_ddg_url(href: str) -> str:
    """Resolve DuckDuckGo ``/l/?uddg=...`` redirect links to the target URL."""
    raw = href.strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0]).strip()
    return raw


class _DuckDuckGoHTMLParser(HTMLParser):
    """Minimal parser for DuckDuckGo's ``/html/`` search results page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict[str, str | None]] = []
        self._current: dict[str, str | None] | None = None
        self._capture: str | None = None
        self._buf: list[str] = []
        self._capture_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        classes = set((attr_map.get("class") or "").split())

        if self._capture is not None:
            self._capture_depth += 1
            return

        if tag == "a" and "result__a" in classes:
            href = attr_map.get("href") or ""
            url = _unwrap_ddg_url(href)
            self._current = {
                "title": "",
                "url": url,
                "snippet": "",
                "published_at": None,
            }
            self.items.append(self._current)
            self._capture = "title"
            self._capture_depth = 1
            self._buf = []
            return

        if self._current is not None and "result__snippet" in classes:
            self._capture = "snippet"
            self._capture_depth = 1
            self._buf = []
            return

        if self._current is not None and "result__timestamp" in classes:
            self._capture = "published_at"
            self._capture_depth = 1
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._capture is None:
            return
        self._capture_depth -= 1
        if self._capture_depth <= 0:
            text = " ".join("".join(self._buf).split())
            if self._current is not None:
                if self._capture == "published_at":
                    self._current["published_at"] = text or None
                else:
                    self._current[self._capture] = text
            self._capture = None
            self._buf = []
            self._capture_depth = 0

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._buf.append(data)


def _is_bot_challenge(status_code: int, html: str) -> bool:
    if status_code in (202, 403):
        return True
    lower = html.lower()
    return any(marker in lower for marker in _BOT_GATE_MARKERS)


class DuckDuckGoSearchProvider:
    """Keyless DuckDuckGo HTML search adapter."""

    def __init__(
        self,
        *,
        endpoint: str = _DEFAULT_ENDPOINT,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._endpoint = endpoint.strip()
        self._timeout = timeout
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return "duckduckgo"

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self._timeout, connect=min(self._timeout, 10.0)),
            transport=self._transport,
            follow_redirects=True,
        )

    async def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        if max_results < 1:
            raise ValueError("max_results must be >= 1")
        cleaned = query.strip()
        if not cleaned:
            return []

        headers = {
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        }
        try:
            async with self._make_client() as client:
                response = await client.post(
                    self._endpoint,
                    data={"q": cleaned},
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            return [SearchResult.make_error(self.provider_name, "timeout", str(exc))]
        except httpx.HTTPError as exc:
            return [SearchResult.make_error(self.provider_name, "connection_error", str(exc))]

        if response.status_code == 429:
            return [
                SearchResult.make_error(
                    self.provider_name, "rate_limited", "HTTP 429 (rate limited)"
                )
            ]

        html = response.text
        if _is_bot_challenge(response.status_code, html):
            return [
                SearchResult.make_error(
                    self.provider_name,
                    "blocked",
                    f"DuckDuckGo anti-bot or access block (HTTP {response.status_code})",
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

        parser = _DuckDuckGoHTMLParser()
        parser.feed(html)

        results: list[SearchResult] = []
        for item in parser.items:
            if len(results) >= max_results:
                break
            url = (item.get("url") or "").strip()
            if not url or not url.startswith(("http://", "https://")):
                continue
            title = (item.get("title") or "").strip() or url
            snippet = (item.get("snippet") or "").strip()
            published_at = item.get("published_at")
            results.append(
                SearchResult(
                    provider=self.provider_name,
                    title=title,
                    url=url,
                    snippet=snippet,
                    published_at=published_at,
                    doc_type=infer_doc_type(url),
                    error=None,
                )
            )
        return results

    async def test_connection(self) -> ConnectionStatus:
        results = await self.search("python", max_results=1)
        if results and results[0].error is not None:
            return ConnectionStatus(
                ok=False, error=results[0].error, detail=results[0].snippet
            )
        return ConnectionStatus(ok=True, detail="ok")
