"""Citation marker map and stream-then-validate contract (architecture §8; roadmap 5.2, 5.3).

Contract (§8):
- Markers: ``[S<n>]`` = indexed project source chunk; ``[W<n>]`` = web-fetched
  discovery source chunk (permitted ONLY in ``web`` mode).
- The marker→chunk map is built at prompt time for the chunks that actually
  entered the request context.
- Stream-then-validate: assistant tokens stream provisionally; after stream
  completion, :func:`validate_citations` checks every emitted marker against
  the request map and active mode, returning per-marker ``valid`` / ``invalid``
  state. The message row and validated citations are persisted ONLY AFTER
  validation finishes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from app.services.retrieval import RetrievedChunk

CitationStatus = Literal["valid", "invalid"]

#: Matches standalone markers ([S1], [W2]) and compound groups ([S1, S2], [S1; W2]).
CITATION_GROUP_RE = re.compile(r"\[([SW]\d+(?:\s*[,;]\s*[SW]\d+)*)\]")
_SINGLE_MARKER_RE = re.compile(r"[SW]\d+")


@dataclass(frozen=True)
class MarkerTarget:
    """One entry in the request-scoped marker → chunk map built at prompt time."""

    marker: str
    kind: Literal["S", "W"]
    chunk_id: int
    source_id: int
    source_title: str
    index_version: int
    page: int | None
    heading_path: str
    score: float
    rank: int


@dataclass(frozen=True)
class ValidatedCitation:
    """Per-marker validation verdict delivered in SSE ``citations`` and stored in DB."""

    marker: str
    chunk_id: int | None
    source_id: int | None
    source_title: str | None
    page: int | None
    heading_path: str | None
    status: CitationStatus
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "marker": self.marker,
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "source_title": self.source_title,
            "page": self.page,
            "heading_path": self.heading_path,
            "status": self.status,
        }
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    def to_provenance_dict(self) -> dict[str, Any]:
        """Compact per-marker entry matching architecture §9 provenance v1 schema."""
        return {
            "marker": self.marker,
            "chunk_id": str(self.chunk_id) if self.chunk_id is not None else None,
            "status": self.status,
        }


def build_marker_map(
    chunks: Sequence[RetrievedChunk],
    *,
    prefix: Literal["S", "W"] = "S",
) -> tuple[list[tuple[str, RetrievedChunk]], dict[str, MarkerTarget]]:
    """Assign 1-based markers (``S1``, ``S2``, …) to context chunks at prompt time."""
    assigned: list[tuple[str, RetrievedChunk]] = []
    marker_map: dict[str, MarkerTarget] = {}
    for idx, chunk in enumerate(chunks, start=1):
        marker = f"{prefix}{idx}"
        assigned.append((marker, chunk))
        marker_map[marker] = MarkerTarget(
            marker=marker,
            kind=prefix,
            chunk_id=chunk.chunk_id,
            source_id=chunk.source_id,
            source_title=chunk.source_title,
            index_version=chunk.index_version,
            page=chunk.page,
            heading_path=chunk.heading_path,
            score=chunk.score,
            rank=chunk.rank,
        )
    return assigned, marker_map


def extract_emitted_markers(text: str) -> list[str]:
    """Extract unique citation markers in order of first appearance from assistant text.

    Supports both standalone markers (``[S1]``, ``[W2]``) and compound groups
    (``[S1, S2]``, ``[S1; S3]``) while ignoring non-citation brackets like
    ``[link](url)`` or ``[1]``.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for group_match in CITATION_GROUP_RE.finditer(text):
        for marker_match in _SINGLE_MARKER_RE.finditer(group_match.group(1)):
            marker = marker_match.group(0)
            if marker not in seen:
                seen.add(marker)
                ordered.append(marker)
    return ordered


def mode_permits_marker_kind(mode: str, kind: str) -> bool:
    """Check whether ``mode`` permits citation markers of ``kind`` (``S`` or ``W``)."""
    if kind == "S":
        return mode in ("sources_only", "assisted", "web")
    if kind == "W":
        return mode == "web"
    return False


def validate_citations(
    assistant_text: str,
    marker_map: Mapping[str, MarkerTarget],
    *,
    mode: str,
) -> list[ValidatedCitation]:
    """Validate every emitted citation marker against the request's marker map and mode (§8).

    Checks:
    1. Marker kind is permitted by ``mode`` (``[W<n>]`` ONLY allowed in ``web`` mode).
    2. Marker exists in ``marker_map`` (i.e. was actually included in the request context).
    3. Target ``chunk_id`` is present.
    """
    validated: list[ValidatedCitation] = []
    for marker in extract_emitted_markers(assistant_text):
        kind = marker[0]
        if not mode_permits_marker_kind(mode, kind):
            validated.append(
                ValidatedCitation(
                    marker=marker,
                    chunk_id=None,
                    source_id=None,
                    source_title=None,
                    page=None,
                    heading_path=None,
                    status="invalid",
                    reason="disallowed_marker_kind_for_mode",
                )
            )
            continue

        target = marker_map.get(marker)
        if target is None or target.kind != kind:
            validated.append(
                ValidatedCitation(
                    marker=marker,
                    chunk_id=None,
                    source_id=None,
                    source_title=None,
                    page=None,
                    heading_path=None,
                    status="invalid",
                    reason="unknown_marker",
                )
            )
            continue

        validated.append(
            ValidatedCitation(
                marker=marker,
                chunk_id=target.chunk_id,
                source_id=target.source_id,
                source_title=target.source_title,
                page=target.page,
                heading_path=target.heading_path,
                status="valid",
            )
        )
    return validated


def citation_summary(citations: Sequence[ValidatedCitation]) -> dict[str, Any]:
    """Summarize valid vs invalid citation counts for SSE events, UI badges, and evals."""
    valid_count = sum(1 for c in citations if c.status == "valid")
    invalid_count = sum(1 for c in citations if c.status == "invalid")
    return {
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "has_invalid": invalid_count > 0,
    }


def _marker_sort_key(marker: str) -> tuple[int, int, str]:
    """Sort citation markers by kind (``S`` before ``W``) and numeric index."""
    if len(marker) >= 2 and marker[0] in ("S", "W") and marker[1:].isdigit():
        kind_rank = 0 if marker[0] == "S" else 1
        return (kind_rank, int(marker[1:]), marker)
    return (2, 0, marker)


def summarize_used_sources(
    citations: Sequence[ValidatedCitation],
) -> list[dict[str, Any]]:
    """Return unique valid cited sources with numerically sorted markers per source."""
    by_source: dict[int, dict[str, Any]] = {}
    marker_chunks: dict[tuple[int, str], int | None] = {}
    used: list[dict[str, Any]] = []
    for cit in citations:
        if cit.status != "valid" or cit.source_id is None:
            continue
        marker_chunks.setdefault((cit.source_id, cit.marker), cit.chunk_id)
        entry = by_source.get(cit.source_id)
        if entry is None:
            entry = {
                "source_id": cit.source_id,
                "source_title": cit.source_title or "",
                "chunk_id": cit.chunk_id,
                "marker": cit.marker,
                "markers": [cit.marker],
            }
            by_source[cit.source_id] = entry
            used.append(entry)
        else:
            markers = entry["markers"]
            if cit.marker not in markers:
                markers.append(cit.marker)
    for entry in used:
        markers = entry["markers"]
        markers.sort(key=_marker_sort_key)
        if markers:
            entry["marker"] = markers[0]
            first_chunk = marker_chunks.get((entry["source_id"], markers[0]))
            if first_chunk is not None:
                entry["chunk_id"] = first_chunk
    return used


def summarize_used_sources_from_dicts(
    citations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group serialized citation dicts by ``source_id`` with numerically sorted valid markers."""
    by_source: dict[int, dict[str, Any]] = {}
    marker_chunks: dict[tuple[int, str], Any] = {}
    used: list[dict[str, Any]] = []
    for item in citations:
        if not isinstance(item, Mapping) or item.get("status") != "valid":
            continue
        sid = item.get("source_id")
        if isinstance(sid, bool) or not isinstance(sid, int):
            continue
        marker = item.get("marker")
        marker_str = marker if isinstance(marker, str) and marker else None
        if marker_str:
            marker_chunks.setdefault((sid, marker_str), item.get("chunk_id"))
        entry = by_source.get(sid)
        if entry is None:
            entry = {
                "source_id": sid,
                "source_title": item.get("source_title") or "",
                "chunk_id": item.get("chunk_id"),
                "marker": marker_str,
                "markers": [marker_str] if marker_str else [],
            }
            by_source[sid] = entry
            used.append(entry)
        elif marker_str and marker_str not in entry["markers"]:
            entry["markers"].append(marker_str)
    for entry in used:
        markers = entry["markers"]
        markers.sort(key=_marker_sort_key)
        if markers:
            entry["marker"] = markers[0]
            first_chunk = marker_chunks.get((entry["source_id"], markers[0]))
            if first_chunk is not None:
                entry["chunk_id"] = first_chunk
    return used
