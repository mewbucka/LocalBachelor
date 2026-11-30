"""SearchProvider protocol and locked SearchResult schema (architecture §4).

Invariant (architecture §4): **SearchResult != Source.** Snippets never enter
chat context; discovery results are candidate cards only, and adding a result
as a source is always an explicit per-card user action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

from app.providers.common import ConnectionStatus

SearchErrorReason = Literal[
    "not_configured",
    "timeout",
    "blocked",
    "rate_limited",
    "connection_error",
    "invalid_response",
    "provider_error",
]

SEARCH_ERROR_REASONS: frozenset[str] = frozenset(
    {
        "not_configured",
        "timeout",
        "blocked",
        "rate_limited",
        "connection_error",
        "invalid_response",
        "provider_error",
    }
)

_EXT_TO_DOC_TYPE: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "txt",
    ".html": "html",
    ".htm": "html",
}


def infer_doc_type(url: str, *, mimetype: str | None = None) -> str | None:
    """Infer a coarse document type from MIME type or URL path extension."""
    if mimetype:
        lower_mime = mimetype.lower().split(";", 1)[0].strip()
        if lower_mime == "application/pdf":
            return "pdf"
        if "wordprocessingml" in lower_mime or lower_mime == "application/msword":
            return "docx"
        if lower_mime == "text/markdown":
            return "markdown"
        if lower_mime == "text/plain":
            return "txt"
        if lower_mime in ("text/html", "application/xhtml+xml"):
            return "html"

    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return None
    path_lower = parsed.path.lower()
    for ext, doc_type in _EXT_TO_DOC_TYPE.items():
        if path_lower.endswith(ext):
            return doc_type
    return "html"


@dataclass(frozen=True)
class SearchResult:
    """Locked discovery candidate schema (architecture §4; roadmap 2.5).

    Fields: ``provider``, ``title``, ``url``, ``snippet``, ``published_at?``,
    ``doc_type?``, ``error?``. When a search fails, providers return a single
    ``SearchResult`` with ``error`` set to a machine-readable reason instead of
    crashing the caller.
    """

    provider: str
    title: str
    url: str
    snippet: str
    published_at: str | None = None
    doc_type: str | None = None
    error: SearchErrorReason | None = None

    @classmethod
    def make_error(
        cls,
        provider: str,
        reason: SearchErrorReason,
        detail: str = "",
    ) -> SearchResult:
        """Build an error-bearing SearchResult with a machine-readable reason."""
        return cls(
            provider=provider,
            title="",
            url="",
            snippet=detail,
            published_at=None,
            doc_type=None,
            error=reason,
        )

    def to_dict(self) -> dict[str, str | None]:
        """Serialize to the locked SearchResult dictionary shape."""
        return {
            "provider": self.provider,
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "published_at": self.published_at,
            "doc_type": self.doc_type,
            "error": self.error,
        }


@runtime_checkable
class SearchProvider(Protocol):
    """Protocol implemented by all web-discovery search adapters (§4)."""

    @property
    def provider_name(self) -> str:
        """Stable identifier of the search provider (e.g. ``searxng``)."""
        ...

    async def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Return up to ``max_results`` candidate results (or a structured error)."""
        ...

    async def test_connection(self) -> ConnectionStatus:
        """Probe provider availability without raising."""
        ...
