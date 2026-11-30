"""HTML/URL extractor via trafilatura (architecture §4, §13; roadmap 3.3)."""

from __future__ import annotations

import trafilatura

from app.services.extractors.base import (
    ExtractionError,
    PageSpan,
    ParsedDoc,
    decode_text,
    detect_language,
    extract_markdown_headings,
)


class HtmlParser:
    """Extractor for HTML documents (fetched via the locked URL guard)."""

    @property
    def parser_version(self) -> str:
        return "html-trafilatura-1"

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        html = decode_text(data).strip()
        if not html:
            raise ExtractionError("empty_content", "HTML document is empty")

        extracted = trafilatura.extract(
            html,
            url=url,
            output_format="markdown",
            include_formatting=True,
            include_comments=False,
            include_tables=True,
        )
        if not extracted or not extracted.strip():
            extracted = trafilatura.extract(
                html,
                url=url,
                include_comments=False,
            )
        if not extracted or not extracted.strip():
            raise ExtractionError(
                "empty_content", "Could not extract main content from HTML document"
            )

        text = extracted.replace("\r\n", "\n").replace("\r", "\n").strip()
        meta = trafilatura.extract_metadata(html, default_url=url)
        meta_title = (meta.title.strip() if meta and meta.title else None) or None
        published_at = (meta.date.strip() if meta and meta.date else None) or None

        headings, h1_title = extract_markdown_headings(text)
        pages = (PageSpan(page=1, text=text, char_start=0, char_end=len(text)),)
        return ParsedDoc(
            text=text,
            pages=pages,
            headings=headings,
            parser_version=self.parser_version,
            lang=detect_language(text),
            title=meta_title or h1_title or url or filename,
            published_at=published_at,
        )
