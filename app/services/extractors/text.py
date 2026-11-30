"""Plain-text and Markdown document parsers (architecture §4; roadmap 3.3)."""

from __future__ import annotations

from app.services.extractors.base import (
    ExtractionError,
    PageSpan,
    ParsedDoc,
    decode_text,
    detect_language,
    extract_markdown_headings,
)


class PlainTextParser:
    """Extractor for ``.txt`` plain-text files."""

    @property
    def parser_version(self) -> str:
        return "txt-1"

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        text = decode_text(data).strip()
        if not text:
            raise ExtractionError("empty_content", "Text document contains no extractable content")
        pages = (PageSpan(page=1, text=text, char_start=0, char_end=len(text)),)
        return ParsedDoc(
            text=text,
            pages=pages,
            headings=(),
            parser_version=self.parser_version,
            lang=detect_language(text),
            title=filename,
        )


class MarkdownParser:
    """Extractor for ``.md`` Markdown files with ATX heading hierarchy."""

    @property
    def parser_version(self) -> str:
        return "md-1"

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        text = decode_text(data).strip()
        if not text:
            raise ExtractionError(
                "empty_content", "Markdown document contains no extractable content"
            )
        headings, h1_title = extract_markdown_headings(text)
        pages = (PageSpan(page=1, text=text, char_start=0, char_end=len(text)),)
        return ParsedDoc(
            text=text,
            pages=pages,
            headings=headings,
            parser_version=self.parser_version,
            lang=detect_language(text),
            title=h1_title or filename,
        )
