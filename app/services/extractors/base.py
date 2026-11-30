"""TextParser protocol and shared document structures (architecture §4; roadmap 3.3)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+#+\s*)?$")


class ExtractionError(RuntimeError):
    """Structured error raised when parsing or fetching a source fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PageSpan:
    """One 1-based page slice within ``ParsedDoc.text``."""

    page: int
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class HeadingSpan:
    """One heading-delimited section within ``ParsedDoc.text``."""

    path: str
    title: str
    level: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ParsedDoc:
    """Normalized extractor output (architecture §4)."""

    text: str
    pages: tuple[PageSpan, ...]
    headings: tuple[HeadingSpan, ...]
    parser_version: str
    lang: str = "und"
    title: str | None = None
    published_at: str | None = None

    def page_for_offset(self, char_offset: int) -> int | None:
        """Return the 1-based page covering ``char_offset``, or ``None``."""
        if not self.pages:
            return None
        for span in self.pages:
            if span.char_start <= char_offset < span.char_end:
                return span.page
        return self.pages[-1].page


@runtime_checkable
class TextParser(Protocol):
    """Protocol for all document extractors (architecture §4)."""

    @property
    def parser_version(self) -> str:
        ...

    def parse(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        url: str | None = None,
    ) -> ParsedDoc:
        ...


def detect_language(text: str) -> str:
    """Lightweight script-based language tagger (``uk`` / ``en`` / ``und``)."""
    cyr = len(_CYRILLIC_RE.findall(text))
    lat = len(_LATIN_RE.findall(text))
    if cyr == 0 and lat == 0:
        return "und"
    if cyr >= lat:
        return "uk"
    return "en"


def decode_text(data: bytes) -> str:
    """Decode raw bytes to normalized UTF-8 text (``\\n`` line endings)."""
    for encoding in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 never fails
        text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def build_heading_spans(
    raw_headings: list[tuple[int, str, int]],
    total_len: int,
) -> tuple[HeadingSpan, ...]:
    """Compute hierarchical ``1.2.3`` paths and section ``[char_start, char_end)`` ranges.

    ``raw_headings`` is a list of ``(level, title, char_start)`` in document order.
    Each heading's section extends until the next heading of the SAME or HIGHER
    (smaller number) level, or ``total_len``.
    """
    if not raw_headings:
        return ()

    counters: list[int] = []
    min_level = min(lvl for lvl, _, _ in raw_headings)
    resolved: list[tuple[str, str, int, int]] = []

    for level, title, start in raw_headings:
        depth = max(1, level - min_level + 1)
        if len(counters) < depth:
            counters.extend([0] * (depth - len(counters)))
        else:
            counters = counters[:depth]
        counters[-1] += 1
        path = ".".join(str(n) for n in counters)
        resolved.append((path, title.strip(), level, start))

    spans: list[HeadingSpan] = []
    for idx, (path, title, level, start) in enumerate(resolved):
        end = total_len
        for nxt_idx in range(idx + 1, len(resolved)):
            if resolved[nxt_idx][2] <= level:
                end = resolved[nxt_idx][3]
                break
        spans.append(
            HeadingSpan(
                path=path,
                title=title,
                level=level,
                char_start=start,
                char_end=max(start, end),
            )
        )
    return tuple(spans)


def extract_markdown_headings(text: str) -> tuple[tuple[HeadingSpan, ...], str | None]:
    """Extract ATX headings (skipping fenced code blocks) + first H1 title."""
    raw: list[tuple[int, str, int]] = []
    first_h1: str | None = None
    in_fence = False
    offset = 0

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            offset += len(line)
            continue
        if not in_fence:
            match = _ATX_HEADING_RE.match(stripped)
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()
                if title:
                    if level == 1 and first_h1 is None:
                        first_h1 = title
                    raw.append((level, title, offset))
        offset += len(line)

    return build_heading_spans(raw, len(text)), first_h1
