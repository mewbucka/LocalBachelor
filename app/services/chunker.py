"""Recursive heading-aware document chunker (architecture §6; roadmap 3.4).

Parameters (settings-driven via ``chunk_target_tokens`` / ``chunk_overlap_tokens``):
- default target size: 400 tokens counted in the **embedding** tokenizer
  (``EmbeddingProvider.estimate_tokens``, falling back to the Cyrillic-safe
  2.0 chars/token estimator per §17 item 2);
- default overlap: 60 tokens;
- strategy: heading-aware section splitting first, then recursive splitting
  (paragraph -> line -> sentence -> clause -> word -> char);
- parent expansion: heading sections that exceed ``target_tokens`` emit a
  parent chunk (``is_parent=True``, ``parent_local_id=None``) and child chunks
  linked via ``parent_local_id`` so retrieval hits expand to their parent;
- ``chunk_config_version``: integer version that changes whenever chunking
  parameters change, triggering a full re-index (§6, §7).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.settings_registry import SETTING_SPECS, resolve_effective_value
from app.providers.common import estimate_tokens_fallback
from app.repositories.settings import SettingsRepository
from app.services.extractors.base import HeadingSpan, ParsedDoc

BASE_CHUNK_CONFIG_VERSION = 1
DEFAULT_CHUNK_TARGET_TOKENS = 400
DEFAULT_CHUNK_OVERLAP_TOKENS = 60

#: Recursive split separators ordered from coarsest semantic boundary to finest.
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", " ")

TokenCounter = Callable[[str], int]


def compute_chunk_config_version(
    target_tokens: int,
    overlap_tokens: int,
    *,
    parent_expansion: bool = True,
    base_version: int = BASE_CHUNK_CONFIG_VERSION,
) -> int:
    """Return a stable positive integer identifying a chunking configuration.

    Default parameters (400 / 60 / parent_expansion=True / base_version=1)
    yield ``1``; any parameter change yields a distinct integer so active
    builds with older parameters are detected as needing a re-index.
    """
    if (
        base_version == BASE_CHUNK_CONFIG_VERSION
        and target_tokens == DEFAULT_CHUNK_TARGET_TOKENS
        and overlap_tokens == DEFAULT_CHUNK_OVERLAP_TOKENS
        and parent_expansion
    ):
        return BASE_CHUNK_CONFIG_VERSION
    key = f"v{base_version}:t={target_tokens}:o={overlap_tokens}:p={int(parent_expansion)}"
    return 2 + (zlib.crc32(key.encode("utf-8")) & 0x7FFFFFFE)


@dataclass(frozen=True)
class ChunkConfig:
    """Validated chunker settings."""

    target_tokens: int = DEFAULT_CHUNK_TARGET_TOKENS
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    parent_expansion: bool = True
    base_version: int = BASE_CHUNK_CONFIG_VERSION

    def __post_init__(self) -> None:
        if self.target_tokens < 1:
            raise ValueError("target_tokens must be >= 1")
        if self.overlap_tokens < 0 or self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < target_tokens")

    @property
    def version(self) -> int:
        return compute_chunk_config_version(
            self.target_tokens,
            self.overlap_tokens,
            parent_expansion=self.parent_expansion,
            base_version=self.base_version,
        )

    @classmethod
    def from_settings(cls, session: Session) -> ChunkConfig:
        """Resolve effective admin-default chunking settings from the DB."""
        admin_repo = SettingsRepository(session, None)
        target, _ = resolve_effective_value(
            SETTING_SPECS["chunk_target_tokens"],
            None,
            admin_repo.get("chunk_target_tokens"),
        )
        overlap, _ = resolve_effective_value(
            SETTING_SPECS["chunk_overlap_tokens"],
            None,
            admin_repo.get("chunk_overlap_tokens"),
        )
        assert isinstance(target, int) and isinstance(overlap, int)
        return cls(target_tokens=target, overlap_tokens=overlap)


@dataclass(frozen=True)
class ChunkDraft:
    """In-memory chunk produced before DB insertion."""

    local_id: int
    parent_local_id: int | None
    is_parent: bool
    text: str
    char_start: int
    char_end: int
    token_count: int
    page: int | None
    heading_path: str
    lang: str
    chunk_config_version: int


def _trim_span(full_text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading/trailing whitespace from ``full_text[start:end]`` preserving offsets."""
    while start < end and full_text[start].isspace():
        start += 1
    while end > start and full_text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _partition_by_headings(doc: ParsedDoc) -> list[tuple[int, int, str]]:
    """Split ``doc.text`` into non-overlapping contiguous heading sections."""
    total = len(doc.text)
    if total == 0:
        return []
    if not doc.headings:
        return [(0, total, "")]

    ordered = sorted(doc.headings, key=lambda h: (h.char_start, h.level))
    # Deduplicate headings starting at the exact same offset (keep deepest).
    deduped: list[HeadingSpan] = []
    for h in ordered:
        if deduped and deduped[-1].char_start == h.char_start:
            deduped[-1] = h
        else:
            deduped.append(h)

    sections: list[tuple[int, int, str]] = []
    if deduped[0].char_start > 0:
        sections.append((0, deduped[0].char_start, ""))

    for idx, heading in enumerate(deduped):
        start = heading.char_start
        end = deduped[idx + 1].char_start if idx + 1 < len(deduped) else total
        if end > start:
            sections.append((start, end, heading.path))
    return sections


def _split_span_by_separator(
    full_text: str,
    start: int,
    end: int,
    sep: str,
) -> list[tuple[int, int]]:
    """Split ``full_text[start:end]`` on ``sep``, keeping punctuation attached to left piece."""
    segment = full_text[start:end]
    pieces: list[tuple[int, int]] = []
    pos = 0
    sep_len = len(sep)
    keep_sep_on_left = sep in (". ", "! ", "? ", "; ")

    while True:
        found = segment.find(sep, pos)
        if found == -1:
            if pos < len(segment):
                pieces.append((start + pos, end))
            break
        split_at = found + (1 if keep_sep_on_left else 0)
        if split_at > pos:
            pieces.append((start + pos, start + split_at))
        pos = found + sep_len
    return pieces


def _hard_split_span(
    full_text: str,
    start: int,
    end: int,
    max_tokens: int,
    token_counter: TokenCounter,
) -> list[tuple[int, int]]:
    """Character-level fallback split when no separator breaks an oversized token."""
    spans: list[tuple[int, int]] = []
    cur = start
    while cur < end:
        # Binary search the largest slice full_text[cur:mid] fitting in max_tokens.
        lo = cur + 1
        hi = end
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_counter(full_text[cur:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        spans.append((cur, best))
        cur = best
    return spans


def _recursive_atomic_spans(
    full_text: str,
    start: int,
    end: int,
    max_tokens: int,
    token_counter: TokenCounter,
    sep_idx: int = 0,
) -> list[tuple[int, int]]:
    """Recursively split ``[start, end)`` into trimmed pieces each ``<= max_tokens``."""
    trimmed = _trim_span(full_text, start, end)
    if trimmed is None:
        return []
    s, e = trimmed
    if token_counter(full_text[s:e]) <= max_tokens:
        return [(s, e)]

    for idx in range(sep_idx, len(_SEPARATORS)):
        sep = _SEPARATORS[idx]
        raw_parts = _split_span_by_separator(full_text, s, e, sep)
        if len(raw_parts) <= 1:
            continue
        out: list[tuple[int, int]] = []
        for ps, pe in raw_parts:
            out.extend(
                _recursive_atomic_spans(full_text, ps, pe, max_tokens, token_counter, idx + 1)
            )
        return out

    return _hard_split_span(full_text, s, e, max_tokens, token_counter)


def _pack_with_overlap(
    full_text: str,
    atoms: list[tuple[int, int]],
    target_tokens: int,
    overlap_tokens: int,
    token_counter: TokenCounter,
) -> list[tuple[int, int]]:
    """Pack atomic spans into chunks ``<= target_tokens`` with trailing overlap."""
    if not atoms:
        return []

    chunks: list[tuple[int, int]] = []
    i = 0
    n = len(atoms)

    while i < n:
        chunk_start = atoms[i][0]
        chunk_end = atoms[i][1]
        j = i + 1
        while j < n:
            cand_end = atoms[j][1]
            if token_counter(full_text[chunk_start:cand_end]) <= target_tokens:
                chunk_end = cand_end
                j += 1
            else:
                break

        trimmed = _trim_span(full_text, chunk_start, chunk_end)
        if trimmed is not None:
            chunks.append(trimmed)

        if j >= n:
            break

        if overlap_tokens <= 0:
            i = j
            continue

        # Walk backward from j-1 to retain up to overlap_tokens while ALWAYS advancing past i.
        next_i = j
        k = j - 1
        while k > i:
            tail_start = atoms[k][0]
            if token_counter(full_text[tail_start:chunk_end]) <= overlap_tokens:
                next_i = k
                k -= 1
            else:
                break
        i = next_i if next_i > i else j

    return chunks


def chunk_document(
    doc: ParsedDoc,
    *,
    token_counter: TokenCounter = estimate_tokens_fallback,
    config: ChunkConfig | None = None,
) -> list[ChunkDraft]:
    """Chunk ``doc`` using recursive heading-aware splitting with optional parent links."""
    cfg = config or ChunkConfig()
    cfg_ver = cfg.version
    sections = _partition_by_headings(doc)
    drafts: list[ChunkDraft] = []
    # Bound macro-parent blocks for huge unstructured sections without headings.
    max_parent_tokens = max(cfg.target_tokens * 6, 2400)

    def _emit(
        *,
        parent_local_id: int | None,
        is_parent: bool,
        start: int,
        end: int,
        heading_path: str,
    ) -> int:
        text = doc.text[start:end]
        local_id = len(drafts)
        drafts.append(
            ChunkDraft(
                local_id=local_id,
                parent_local_id=parent_local_id,
                is_parent=is_parent,
                text=text,
                char_start=start,
                char_end=end,
                token_count=token_counter(text),
                page=doc.page_for_offset(start),
                heading_path=heading_path,
                lang=doc.lang,
                chunk_config_version=cfg_ver,
            )
        )
        return local_id

    for sec_start, sec_end, heading_path in sections:
        trimmed = _trim_span(doc.text, sec_start, sec_end)
        if trimmed is None:
            continue
        s, e = trimmed
        sec_tokens = token_counter(doc.text[s:e])

        if sec_tokens <= cfg.target_tokens:
            _emit(
                parent_local_id=None,
                is_parent=False,
                start=s,
                end=e,
                heading_path=heading_path,
            )
            continue

        # Partition into one or more parent blocks (usually 1 per heading section).
        if sec_tokens <= max_parent_tokens:
            parent_blocks = [(s, e)]
        else:
            macro_atoms = _recursive_atomic_spans(
                doc.text, s, e, max_parent_tokens, token_counter
            )
            parent_blocks = _pack_with_overlap(
                doc.text, macro_atoms, max_parent_tokens, 0, token_counter
            )

        for pb_start, pb_end in parent_blocks:
            atom_limit = (
                min(cfg.target_tokens, cfg.overlap_tokens)
                if cfg.overlap_tokens > 0
                else cfg.target_tokens
            )
            atoms = _recursive_atomic_spans(
                doc.text, pb_start, pb_end, atom_limit, token_counter
            )
            child_spans = _pack_with_overlap(
                doc.text, atoms, cfg.target_tokens, cfg.overlap_tokens, token_counter
            )
            if len(child_spans) <= 1:
                cs, ce = child_spans[0] if child_spans else (pb_start, pb_end)
                _emit(
                    parent_local_id=None,
                    is_parent=False,
                    start=cs,
                    end=ce,
                    heading_path=heading_path,
                )
                continue

            parent_id: int | None = None
            if cfg.parent_expansion:
                parent_id = _emit(
                    parent_local_id=None,
                    is_parent=True,
                    start=pb_start,
                    end=pb_end,
                    heading_path=heading_path,
                )
            for cs, ce in child_spans:
                _emit(
                    parent_local_id=parent_id,
                    is_parent=False,
                    start=cs,
                    end=ce,
                    heading_path=heading_path,
                )

    return drafts
