"""PDF document parser using pypdf (architecture §4; roadmap 3.3)."""

from __future__ import annotations

import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.services.extractors.base import (
    ExtractionError,
    PageSpan,
    ParsedDoc,
    build_heading_spans,
    detect_language,
)

# Matches standalone numbered headings such as "1. Introduction" or "2.1 Methods".
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+){0,3})[.)]?\s+([A-ZА-ЯІЇЄҐ][^\n]{2,120})$")


def _extract_pdf_headings(text: str) -> list[tuple[int, str, int]]:
    raw: list[tuple[int, str, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        match = _NUMBERED_HEADING_RE.match(stripped)
        if match and not stripped.endswith((".", ";", ",")):
            num_str, title = match.group(1), match.group(2).strip()
            level = num_str.count(".") + 1
            raw.append((level, f"{num_str} {title}", offset))
        offset += len(line)
    return raw


class PdfParser:
    """Extractor for PDF files preserving 1-based page spans and offsets."""

    @property
    def parser_version(self) -> str:
        return "pdf-1"

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        if not data:
            raise ExtractionError("empty_content", "PDF file is empty")
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ExtractionError("corrupt_file", "Encrypted PDF files are not supported")
        except ExtractionError:
            raise
        except (PdfReadError, Exception) as exc:
            raise ExtractionError("corrupt_file", f"Failed to read PDF: {exc}") from exc

        parts: list[str] = []
        pages: list[PageSpan] = []
        cursor = 0

        for idx, page in enumerate(reader.pages, start=1):
            try:
                raw_page = page.extract_text() or ""
            except Exception as exc:
                raise ExtractionError(
                    "corrupt_file", f"Failed to extract text from PDF page {idx}: {exc}"
                ) from exc
            cleaned = raw_page.replace("\r\n", "\n").replace("\r", "\n").strip()
            if parts:
                parts.append("\n\n")
                cursor += 2
            start = cursor
            parts.append(cleaned)
            cursor += len(cleaned)
            pages.append(PageSpan(page=idx, text=cleaned, char_start=start, char_end=cursor))

        full_text = "".join(parts).strip()
        if not full_text:
            raise ExtractionError(
                "empty_content", "PDF contains no extractable text layer"
            )

        meta_title: str | None = None
        if reader.metadata and reader.metadata.title:
            candidate = str(reader.metadata.title).strip()
            if candidate:
                meta_title = candidate

        headings = build_heading_spans(_extract_pdf_headings(full_text), len(full_text))
        return ParsedDoc(
            text=full_text,
            pages=tuple(pages),
            headings=headings,
            parser_version=self.parser_version,
            lang=detect_language(full_text),
            title=meta_title or filename,
        )
