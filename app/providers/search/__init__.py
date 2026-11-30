"""Search provider protocol and adapters (architecture §4; roadmap 2.5)."""

from __future__ import annotations

from app.providers.search.base import (
    SEARCH_ERROR_REASONS,
    SearchErrorReason,
    SearchProvider,
    SearchResult,
    infer_doc_type,
)
from app.providers.search.duckduckgo import DuckDuckGoSearchProvider
from app.providers.search.searxng import SearXNGSearchProvider

__all__ = [
    "DuckDuckGoSearchProvider",
    "SEARCH_ERROR_REASONS",
    "SearchErrorReason",
    "SearchProvider",
    "SearchResult",
    "SearXNGSearchProvider",
    "infer_doc_type",
]
