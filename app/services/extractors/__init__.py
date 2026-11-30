"""Document extractors and locked URL fetch guard (architecture §4, §13; roadmap 3.3)."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from app.services.extractors.base import (
    ExtractionError,
    HeadingSpan,
    PageSpan,
    ParsedDoc,
    TextParser,
    detect_language,
)
from app.services.extractors.docx import DocxParser
from app.services.extractors.html import HtmlParser
from app.services.extractors.pdf import PdfParser
from app.services.extractors.text import MarkdownParser, PlainTextParser
from app.services.extractors.url_guard import (
    ALLOWED_SCHEMES,
    FETCH_TIMEOUT_SECONDS,
    MAX_BODY_BYTES,
    MAX_REDIRECTS,
    FetchedUrl,
    UrlGuardError,
    default_dns_resolver,
    fetch_url_guarded,
    is_blocked_ip,
    normalize_url_for_dedupe,
    url_dedupe_key,
    validate_url_and_resolve,
)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm"}
)

_EXT_PARSERS: dict[str, TextParser] = {
    ".pdf": PdfParser(),
    ".docx": DocxParser(),
    ".md": MarkdownParser(),
    ".markdown": MarkdownParser(),
    ".txt": PlainTextParser(),
    ".html": HtmlParser(),
    ".htm": HtmlParser(),
}

_MIME_PARSERS: dict[str, TextParser] = {
    "application/pdf": PdfParser(),
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": DocxParser(),
    "text/markdown": MarkdownParser(),
    "text/plain": PlainTextParser(),
    "text/html": HtmlParser(),
    "application/xhtml+xml": HtmlParser(),
}


def select_parser(
    *,
    filename: str | None = None,
    content_type: str | None = None,
    url: str | None = None,
) -> TextParser:
    """Select the appropriate ``TextParser`` from filename, MIME type, or URL."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _EXT_PARSERS:
            return _EXT_PARSERS[ext]
    if content_type:
        mime = content_type.split(";", 1)[0].strip().lower()
        if mime in _MIME_PARSERS:
            return _MIME_PARSERS[mime]
    if url:
        ext = Path(urlsplit(url).path).suffix.lower()
        if ext in _EXT_PARSERS:
            return _EXT_PARSERS[ext]
        return HtmlParser()
    raise ExtractionError(
        "unsupported_format",
        f"Unsupported document format (filename={filename!r}, content_type={content_type!r})",
    )


def parse_document(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    url: str | None = None,
) -> ParsedDoc:
    """Select a parser and parse ``data`` into a :class:`ParsedDoc`."""
    parser = select_parser(filename=filename, content_type=content_type, url=url)
    return parser.parse(data, filename=filename, url=url)


__all__ = [
    "ALLOWED_SCHEMES",
    "FETCH_TIMEOUT_SECONDS",
    "MAX_BODY_BYTES",
    "MAX_REDIRECTS",
    "SUPPORTED_EXTENSIONS",
    "DocxParser",
    "ExtractionError",
    "FetchedUrl",
    "HeadingSpan",
    "HtmlParser",
    "MarkdownParser",
    "PageSpan",
    "ParsedDoc",
    "PdfParser",
    "PlainTextParser",
    "TextParser",
    "UrlGuardError",
    "default_dns_resolver",
    "detect_language",
    "fetch_url_guarded",
    "is_blocked_ip",
    "normalize_url_for_dedupe",
    "parse_document",
    "select_parser",
    "url_dedupe_key",
    "validate_url_and_resolve",
]
