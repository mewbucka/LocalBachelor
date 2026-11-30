"""DOCX document parser using python-docx (architecture §4; roadmap 3.3)."""

from __future__ import annotations

import io
import re

from docx import Document

from app.services.extractors.base import (
    ExtractionError,
    PageSpan,
    ParsedDoc,
    build_heading_spans,
    detect_language,
)

_HEADING_STYLE_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)


class DocxParser:
    """Extractor for ``.docx`` documents preserving heading hierarchy."""

    @property
    def parser_version(self) -> str:
        return "docx-1"

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        if not data:
            raise ExtractionError("empty_content", "DOCX file is empty")
        try:
            doc = Document(io.BytesIO(data))
        except Exception as exc:
            raise ExtractionError("corrupt_file", f"Failed to read DOCX: {exc}") from exc

        parts: list[str] = []
        raw_headings: list[tuple[int, str, int]] = []
        cursor = 0
        first_heading: str | None = None

        for para in doc.paragraphs:
            line = para.text.strip()
            if not line:
                continue
            if parts:
                parts.append("\n\n")
                cursor += 2
            start = cursor
            style_name = (para.style.name if para.style is not None else "") or ""
            match = _HEADING_STYLE_RE.match(style_name.strip())
            if match:
                level = int(match.group(1))
                raw_headings.append((level, line, start))
                if first_heading is None and level == 1:
                    first_heading = line
            elif style_name.strip().lower() == "title":
                raw_headings.append((1, line, start))
                if first_heading is None:
                    first_heading = line
            parts.append(line)
            cursor += len(line)

        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if not cells:
                    continue
                row_text = " | ".join(cells)
                if parts:
                    parts.append("\n\n")
                    cursor += 2
                parts.append(row_text)
                cursor += len(row_text)

        full_text = "".join(parts).strip()
        if not full_text:
            raise ExtractionError("empty_content", "DOCX document contains no extractable text")

        core_title = (doc.core_properties.title or "").strip() if doc.core_properties else ""
        headings = build_heading_spans(raw_headings, len(full_text))
        pages = (PageSpan(page=1, text=full_text, char_start=0, char_end=len(full_text)),)
        return ParsedDoc(
            text=full_text,
            pages=pages,
            headings=headings,
            parser_version=self.parser_version,
            lang=detect_language(full_text),
            title=core_title or first_heading or filename,
        )
