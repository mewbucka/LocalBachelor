"""Hybrid retrieval: SQLiteVecStore KNN + FTS5 BM25 via RRF (architecture §6, §11; roadmap 4.1).

Key invariants enforced on every call:
- **Tenant isolation (§11):** every query filters by ``owner_id`` and ``project_id``
  (only sources owned by ``owner_id`` inside ``project_id`` are searched).
- **Active index version (§7):** only chunks whose ``index_version`` matches
  ``sources.active_index_version`` are eligible; building/retired/abandoned builds
  are never returned.
- **Hybrid RRF fusion (§6, §17 #6):** combines top-``candidates`` (default 10)
  FTS5 BM25 hits and top-``candidates`` cosine KNN hits using Reciprocal Rank
  Fusion with ``k = 60``.
- **Parent expansion + dedupe (§6):** hits sharing a ``parent_id`` are deduplicated
  to one representative (keeping the highest-ranked leaf for span highlighting)
  and expanded to the parent heading-section text for prompt context.
- **No cross-user retrieval cache (§6, §11):** retrieval caching is disabled in v1.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.core.settings_registry import SETTING_SPECS, resolve_effective_value
from app.db.vec import vec_table_name
from app.models import Chunk, IndexBuild, Source, User
from app.providers.embeddings.base import EmbeddingProvider, EmbeddingProviderError
from app.providers.reranker import IdentityReranker, Reranker
from app.providers.vectorstore import SQLiteVecStore, list_vec_tables
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository

DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 12
DEFAULT_TOP_K = 5
DEFAULT_PARENT_CHUNK_EXPANSION = True

#: Matches Unicode letter/digit runs (English, Ukrainian/Cyrillic, numbers).
_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


@dataclass(frozen=True)
class Bm25Hit:
    """One FTS5 BM25 match (``score = -raw_bm25`` so higher is more relevant)."""

    chunk_id: int
    source_id: int
    index_version: int
    rank: int
    raw_bm25: float
    score: float


@dataclass(frozen=True)
class VectorSearchHit:
    """One cosine KNN match from ``SQLiteVecStore``."""

    chunk_id: int
    source_id: int
    index_version: int
    rank: int
    distance: float
    score: float


@dataclass(frozen=True)
class FusedCandidate:
    """Trace entry for one leaf chunk after RRF fusion and parent deduplication."""

    chunk_id: int
    parent_id: int | None
    source_id: int
    source_title: str
    index_version: int
    bm25_rank: int | None
    bm25_score: float | None
    vector_rank: int | None
    vector_score: float | None
    rrf_score: float
    fused_rank: int
    deduped_into_group: int | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """One final retrieved chunk ready for prompt assembly, viewer highlight, and provenance."""

    chunk_id: int
    parent_id: int | None
    source_id: int
    source_title: str
    source_kind: str
    source_url: str | None
    index_version: int
    page: int | None
    heading_path: str
    char_start: int
    char_end: int
    text: str
    matched_text: str
    expanded: bool
    score: float
    rank: int
    bm25_rank: int | None
    bm25_score: float | None
    vector_rank: int | None
    vector_score: float | None
    rrf_score: float


@dataclass(frozen=True)
class RetrievalResult:
    """Complete output of one hybrid retrieval execution, including debug fusion trace."""

    query: str
    project_id: int
    owner_id: int
    top_k: int
    candidates: int
    rrf_k: int
    fts_query: str
    vector_used: bool
    vector_error: str | None
    bm25_hits: list[Bm25Hit]
    vector_hits: list[VectorSearchHit]
    fused_candidates: list[FusedCandidate]
    chunks: list[RetrievedChunk]
    index_versions: dict[int, int]


def build_fts5_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression from arbitrary EN/UK user text.

    Extracts Unicode word tokens, deduplicates preserving order, wraps each
    token in double quotes (neutralizing FTS5 operators and punctuation), and
    joins them with ``OR`` so BM25 naturally ranks chunks matching more terms
    higher.
    """
    seen: set[str] = set()
    terms: list[str] = []
    for match in _TOKEN_RE.finditer(query):
        tok = match.group(0)
        low = tok.casefold()
        if low in seen:
            continue
        seen.add(low)
        escaped = tok.replace('"', '""')
        terms.append(f'"{escaped}"')
    return " OR ".join(terms)


def resolve_user_top_k(session: Session, owner_id: int) -> int:
    """Resolve effective ``top_k`` for ``owner_id`` (own -> admin-default -> code-default)."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["top_k"]
    val, _ = resolve_effective_value(spec, own_repo.get("top_k"), admin_repo.get("top_k"))
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else DEFAULT_TOP_K


def resolve_user_retrieval_candidates(session: Session, owner_id: int) -> int:
    """Resolve effective ``retrieval_candidates`` for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["retrieval_candidates"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("retrieval_candidates"),
        admin_repo.get("retrieval_candidates"),
    )
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else DEFAULT_CANDIDATES


def resolve_user_parent_chunk_expansion(session: Session, owner_id: int) -> bool:
    """Resolve effective ``parent_chunk_expansion`` for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["parent_chunk_expansion"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("parent_chunk_expansion"),
        admin_repo.get("parent_chunk_expansion"),
    )
    return val if isinstance(val, bool) else DEFAULT_PARENT_CHUNK_EXPANSION


def _active_project_sources(
    session: Session,
    *,
    owner_id: int,
    project_id: int,
) -> list[Source]:
    """Return all sources in ``project_id`` owned by ``owner_id`` with an active index."""
    stmt = (
        select(Source)
        .where(
            Source.owner_id == owner_id,
            Source.project_id == project_id,
            Source.active_index_version.is_not(None),
        )
        .order_by(Source.id.asc())
    )
    return list(session.scalars(stmt))


def search_bm25(
    session: Session,
    *,
    owner_id: int,
    project_id: int,
    query: str,
    limit: int = DEFAULT_CANDIDATES,
) -> tuple[str, list[Bm25Hit]]:
    """Run tenant-scoped, active-version-only FTS5 BM25 search over ``chunks_fts``."""
    fts_query = build_fts5_query(query)
    if not fts_query or limit < 1:
        return fts_query, []

    sql = text(
        "SELECT chunks_fts.chunk_id, c.source_id, c.index_version, "
        "       bm25(chunks_fts) AS raw_bm25 "
        "FROM chunks_fts "
        "JOIN chunks AS c ON c.id = chunks_fts.chunk_id "
        "JOIN sources AS s ON s.id = c.source_id "
        "WHERE chunks_fts MATCH :fts_query "
        "  AND c.owner_id = :owner_id "
        "  AND s.owner_id = :owner_id "
        "  AND s.project_id = :project_id "
        "  AND s.active_index_version IS NOT NULL "
        "  AND c.index_version = s.active_index_version "
        "  AND chunks_fts.owner_id = :owner_id "
        "  AND chunks_fts.source_id = s.id "
        "  AND chunks_fts.index_version = s.active_index_version "
        "ORDER BY raw_bm25 ASC, chunks_fts.chunk_id ASC "
        "LIMIT :limit"
    )
    rows = session.execute(
        sql,
        {
            "fts_query": fts_query,
            "owner_id": owner_id,
            "project_id": project_id,
            "limit": limit,
        },
    ).fetchall()

    hits: list[Bm25Hit] = []
    for idx, row in enumerate(rows, start=1):
        raw_val = float(row[3])
        hits.append(
            Bm25Hit(
                chunk_id=int(row[0]),
                source_id=int(row[1]),
                index_version=int(row[2]),
                rank=idx,
                raw_bm25=raw_val,
                score=-raw_val,
            )
        )
    return fts_query, hits


def _source_active_dim(session: Session, source: Source) -> int | None:
    """Return the embedding dimension of ``source``'s active index build."""
    if source.active_index_version is None:
        return None
    dim = session.scalar(
        select(IndexBuild.embedding_dim).where(
            IndexBuild.source_id == source.id,
            IndexBuild.index_version == source.active_index_version,
        )
    )
    if isinstance(dim, int) and dim > 0:
        return dim
    # Fallback to chunk metadata if no IndexBuild row exists (e.g. direct unit-test seeding).
    chunk_dim = session.scalar(
        select(Chunk.embedding_dim)
        .where(
            Chunk.source_id == source.id,
            Chunk.owner_id == source.owner_id,
            Chunk.index_version == source.active_index_version,
        )
        .limit(1)
    )
    return int(chunk_dim) if isinstance(chunk_dim, int) and chunk_dim > 0 else None


def search_vector(
    session: Session,
    engine: Engine,
    *,
    owner_id: int,
    project_id: int,
    query_vector: Sequence[float],
    limit: int = DEFAULT_CANDIDATES,
    active_sources: Sequence[Source] | None = None,
) -> list[VectorSearchHit]:
    """Run tenant-scoped, active-version-only cosine KNN via ``SQLiteVecStore``."""
    dim = len(query_vector)
    if dim == 0 or limit < 1:
        return []

    sources = (
        list(active_sources)
        if active_sources is not None
        else _active_project_sources(session, owner_id=owner_id, project_id=project_id)
    )
    if not sources:
        return []

    table = vec_table_name(dim)
    existing_tables = set(list_vec_tables(session.connection()))
    if table not in existing_tables:
        return []

    store = SQLiteVecStore(engine, dim=dim, ensure_table=False)
    conn = session.connection()
    raw_hits: list[tuple[float, int, int, int, float]] = []

    for src in sources:
        if src.owner_id != owner_id or src.project_id != project_id:
            continue
        if src.active_index_version is None:
            continue
        src_dim = _source_active_dim(session, src)
        if src_dim is not None and src_dim != dim:
            continue
        vec_hits = store.knn(
            query_vector,
            k=limit,
            filters={
                "owner_id": owner_id,
                "source_id": src.id,
                "index_version": src.active_index_version,
            },
            conn=conn,
        )
        for vh in vec_hits:
            raw_hits.append((vh.distance, vh.chunk_id, src.id, src.active_index_version, vh.score))

    if not raw_hits:
        return []

    # Verify returned chunk IDs against active chunks in relational DB (defense in depth).
    cand_ids = {item[1] for item in raw_hits}
    valid_rows = session.execute(
        select(Chunk.id, Chunk.source_id, Chunk.index_version)
        .join(Source, Source.id == Chunk.source_id)
        .where(
            Chunk.id.in_(cand_ids),
            Chunk.owner_id == owner_id,
            Source.owner_id == owner_id,
            Source.project_id == project_id,
            Source.active_index_version.is_not(None),
            Chunk.index_version == Source.active_index_version,
        )
    ).all()
    valid_map = {(int(r[0]), int(r[1]), int(r[2])) for r in valid_rows}

    filtered = [item for item in raw_hits if (item[1], item[2], item[3]) in valid_map]
    filtered.sort(key=lambda item: (item[0], item[1]))
    top = filtered[:limit]

    return [
        VectorSearchHit(
            chunk_id=chunk_id,
            source_id=source_id,
            index_version=index_version,
            rank=idx,
            distance=distance,
            score=score,
        )
        for idx, (distance, chunk_id, source_id, index_version, score) in enumerate(top, start=1)
    ]


@dataclass(frozen=True)
class _RrfRow:
    chunk_id: int
    bm25_rank: int | None
    bm25_score: float | None
    vector_rank: int | None
    vector_score: float | None
    rrf_score: float


def fuse_rrf(
    bm25_hits: Sequence[Bm25Hit],
    vector_hits: Sequence[VectorSearchHit],
    *,
    rrf_k: int = DEFAULT_RRF_K,
    limit: int = DEFAULT_CANDIDATES,
) -> list[_RrfRow]:
    """Combine BM25 and vector rankings with Reciprocal Rank Fusion (``k = 60``)."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    bm25_by_id = {h.chunk_id: h for h in bm25_hits}
    vec_by_id = {h.chunk_id: h for h in vector_hits}
    all_ids = set(bm25_by_id) | set(vec_by_id)

    rows: list[_RrfRow] = []
    for cid in all_ids:
        bh = bm25_by_id.get(cid)
        vh = vec_by_id.get(cid)
        score = 0.0
        if bh is not None:
            score += 1.0 / (rrf_k + bh.rank)
        if vh is not None:
            score += 1.0 / (rrf_k + vh.rank)
        rows.append(
            _RrfRow(
                chunk_id=cid,
                bm25_rank=bh.rank if bh is not None else None,
                bm25_score=bh.score if bh is not None else None,
                vector_rank=vh.rank if vh is not None else None,
                vector_score=vh.score if vh is not None else None,
                rrf_score=score,
            )
        )

    rows.sort(
        key=lambda r: (
            -r.rrf_score,
            -(r.vector_score if r.vector_score is not None else -1e9),
            -(r.bm25_score if r.bm25_score is not None else -1e9),
            r.chunk_id,
        )
    )
    return rows[:limit]


async def retrieve(
    session: Session,
    engine: Engine,
    *,
    owner_id: int,
    project_id: int,
    query: str,
    embedding_provider: EmbeddingProvider | None = None,
    query_vector: Sequence[float] | None = None,
    top_k: int | None = None,
    candidates: int | None = None,
    rrf_k: int = DEFAULT_RRF_K,
    parent_expansion: bool | None = None,
    dedupe_by_parent: bool = True,
    reranker: Reranker | None = None,
) -> RetrievalResult:
    """Execute hybrid retrieval (BM25 + vector KNN -> RRF -> parent expansion + dedupe).

    No cross-user caching is performed (disabled in v1 per architecture §6, §11).
    """
    resolved_top_k = top_k if top_k is not None else resolve_user_top_k(session, owner_id)
    if resolved_top_k < 1:
        raise ValueError("top_k must be >= 1")
    resolved_candidates = (
        candidates
        if candidates is not None
        else resolve_user_retrieval_candidates(session, owner_id)
    )
    resolved_parent_expansion = (
        parent_expansion
        if parent_expansion is not None
        else resolve_user_parent_chunk_expansion(session, owner_id)
    )
    effective_candidates = max(resolved_candidates, resolved_top_k)

    # Tenant check: verify project belongs to owner_id.
    project = ProjectRepository(session, owner_id).get(project_id)
    if project is None:
        return RetrievalResult(
            query=query,
            project_id=project_id,
            owner_id=owner_id,
            top_k=resolved_top_k,
            candidates=effective_candidates,
            rrf_k=rrf_k,
            fts_query="",
            vector_used=False,
            vector_error=None,
            bm25_hits=[],
            vector_hits=[],
            fused_candidates=[],
            chunks=[],
            index_versions={},
        )

    active_sources = _active_project_sources(session, owner_id=owner_id, project_id=project_id)
    if not active_sources:
        return RetrievalResult(
            query=query,
            project_id=project_id,
            owner_id=owner_id,
            top_k=resolved_top_k,
            candidates=effective_candidates,
            rrf_k=rrf_k,
            fts_query=build_fts5_query(query),
            vector_used=False,
            vector_error=None,
            bm25_hits=[],
            vector_hits=[],
            fused_candidates=[],
            chunks=[],
            index_versions={},
        )

    # 1. BM25 (FTS5) candidate search.
    fts_query, bm25_hits = search_bm25(
        session,
        owner_id=owner_id,
        project_id=project_id,
        query=query,
        limit=effective_candidates,
    )

    # 2. Vector KNN (sqlite-vec cosine) candidate search.
    vector_used = False
    vector_error: str | None = None
    vec: Sequence[float] | None = query_vector
    if vec is not None:
        vector_used = True
    elif embedding_provider is not None and query.strip():
        try:
            vectors = await embedding_provider.embed([query], kind="query")
            if vectors:
                vec = vectors[0]
                vector_used = True
        except EmbeddingProviderError as exc:
            vector_error = f"{exc.code}: {exc.message}"

    vector_hits: list[VectorSearchHit] = []
    if vec is not None:
        vector_hits = search_vector(
            session,
            engine,
            owner_id=owner_id,
            project_id=project_id,
            query_vector=vec,
            limit=effective_candidates,
            active_sources=active_sources,
        )

    # 3. RRF fusion (candidates -> fused ranking).
    fused_rows = fuse_rrf(bm25_hits, vector_hits, rrf_k=rrf_k, limit=effective_candidates)
    if not fused_rows:
        return RetrievalResult(
            query=query,
            project_id=project_id,
            owner_id=owner_id,
            top_k=resolved_top_k,
            candidates=effective_candidates,
            rrf_k=rrf_k,
            fts_query=fts_query,
            vector_used=vector_used,
            vector_error=vector_error,
            bm25_hits=bm25_hits,
            vector_hits=vector_hits,
            fused_candidates=[],
            chunks=[],
            index_versions={},
        )

    # 4. Load active leaf chunks, parent chunks, and source metadata (tenant-scoped).
    source_by_id = {s.id: s for s in active_sources}
    fused_chunk_ids = [r.chunk_id for r in fused_rows]
    leaf_rows = list(
        session.scalars(
            select(Chunk)
            .join(Source, Source.id == Chunk.source_id)
            .where(
                Chunk.id.in_(fused_chunk_ids),
                Chunk.owner_id == owner_id,
                Source.owner_id == owner_id,
                Source.project_id == project_id,
                Source.active_index_version.is_not(None),
                Chunk.index_version == Source.active_index_version,
            )
        )
    )
    leaf_by_id = {c.id: c for c in leaf_rows}

    parent_ids = {c.parent_id for c in leaf_rows if c.parent_id is not None}
    parent_by_id: dict[int, Chunk] = {}
    if parent_ids:
        parents = list(
            session.scalars(
                select(Chunk)
                .join(Source, Source.id == Chunk.source_id)
                .where(
                    Chunk.id.in_(parent_ids),
                    Chunk.owner_id == owner_id,
                    Source.owner_id == owner_id,
                    Source.project_id == project_id,
                    Source.active_index_version.is_not(None),
                    Chunk.index_version == Source.active_index_version,
                )
            )
        )
        parent_by_id = {p.id: p for p in parents}

    # 5. Parent chunk expansion + deduplication by parent -> top_k.
    seen_groups: set[int] = set()
    fused_trace: list[FusedCandidate] = []
    expanded_chunks: list[RetrievedChunk] = []

    for fused_rank, rrf_row in enumerate(fused_rows, start=1):
        leaf = leaf_by_id.get(rrf_row.chunk_id)
        if leaf is None:
            continue
        source = source_by_id.get(leaf.source_id)
        if source is None:
            continue

        group_key = leaf.parent_id if leaf.parent_id is not None else leaf.id
        is_duplicate = dedupe_by_parent and group_key in seen_groups

        fused_trace.append(
            FusedCandidate(
                chunk_id=leaf.id,
                parent_id=leaf.parent_id,
                source_id=source.id,
                source_title=source.title,
                index_version=leaf.index_version,
                bm25_rank=rrf_row.bm25_rank,
                bm25_score=rrf_row.bm25_score,
                vector_rank=rrf_row.vector_rank,
                vector_score=rrf_row.vector_score,
                rrf_score=rrf_row.rrf_score,
                fused_rank=fused_rank,
                deduped_into_group=group_key if is_duplicate else None,
            )
        )
        if is_duplicate:
            continue
        seen_groups.add(group_key)

        parent = parent_by_id.get(leaf.parent_id) if leaf.parent_id is not None else None
        should_expand = resolved_parent_expansion and parent is not None
        context_text = parent.text if should_expand and parent is not None else leaf.text

        expanded_chunks.append(
            RetrievedChunk(
                chunk_id=leaf.id,
                parent_id=leaf.parent_id,
                source_id=source.id,
                source_title=source.title,
                source_kind=source.kind,
                source_url=source.url,
                index_version=leaf.index_version,
                page=leaf.page,
                heading_path=leaf.heading_path,
                char_start=leaf.char_start,
                char_end=leaf.char_end,
                text=context_text,
                matched_text=leaf.text,
                expanded=should_expand,
                score=rrf_row.rrf_score,
                rank=len(expanded_chunks) + 1,
                bm25_rank=rrf_row.bm25_rank,
                bm25_score=rrf_row.bm25_score,
                vector_rank=rrf_row.vector_rank,
                vector_score=rrf_row.vector_score,
                rrf_score=rrf_row.rrf_score,
            )
        )

    active_reranker = reranker if reranker is not None else IdentityReranker()
    reranked = await active_reranker.rerank(query, expanded_chunks)
    final_chunks = [
        replace(chunk, rank=idx) for idx, chunk in enumerate(reranked[:resolved_top_k], start=1)
    ]
    index_versions = {c.source_id: c.index_version for c in final_chunks}

    return RetrievalResult(
        query=query,
        project_id=project_id,
        owner_id=owner_id,
        top_k=resolved_top_k,
        candidates=effective_candidates,
        rrf_k=rrf_k,
        fts_query=fts_query,
        vector_used=vector_used,
        vector_error=vector_error,
        bm25_hits=bm25_hits,
        vector_hits=vector_hits,
        fused_candidates=fused_trace,
        chunks=final_chunks,
        index_versions=index_versions,
    )
