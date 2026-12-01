"""Retrieval debug API: BM25, vector, and RRF trace (architecture §12; roadmap 4.2)."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import User
from app.repositories.projects import ProjectRepository
from app.services.indexer import resolve_user_embedding_provider
from app.services.retrieval import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    RetrievalResult,
    retrieve,
)

router = APIRouter(tags=["retrieval"])


class RetrievalRequest(BaseModel):
    project_id: int
    query: str
    top_k: int | None = Field(default=None, ge=1, le=20)
    candidates: int = Field(default=DEFAULT_CANDIDATES, ge=1, le=50)
    rrf_k: int = Field(default=DEFAULT_RRF_K, ge=1, le=1000)
    parent_expansion: bool = True
    dedupe_by_parent: bool = True


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


def _provider_transport(request: Request) -> httpx.AsyncBaseTransport | None:
    transport = getattr(request.app.state, "provider_transport", None)
    return transport if isinstance(transport, httpx.AsyncBaseTransport) else None


def serialize_retrieval_result(result: RetrievalResult) -> dict[str, object]:
    """Serialize a :class:`RetrievalResult` including full BM25, vector, and RRF trace."""
    return {
        "query": result.query,
        "project_id": result.project_id,
        "top_k": result.top_k,
        "candidates": result.candidates,
        "rrf_k": result.rrf_k,
        "fts_query": result.fts_query,
        "vector_used": result.vector_used,
        "vector_error": result.vector_error,
        "index_versions": {str(sid): ver for sid, ver in result.index_versions.items()},
        "bm25_hits": [
            {
                "chunk_id": h.chunk_id,
                "source_id": h.source_id,
                "index_version": h.index_version,
                "rank": h.rank,
                "raw_bm25": h.raw_bm25,
                "score": h.score,
            }
            for h in result.bm25_hits
        ],
        "vector_hits": [
            {
                "chunk_id": h.chunk_id,
                "source_id": h.source_id,
                "index_version": h.index_version,
                "rank": h.rank,
                "distance": h.distance,
                "score": h.score,
            }
            for h in result.vector_hits
        ],
        "fusion_trace": [
            {
                "chunk_id": fc.chunk_id,
                "parent_id": fc.parent_id,
                "source_id": fc.source_id,
                "source_title": fc.source_title,
                "index_version": fc.index_version,
                "bm25_rank": fc.bm25_rank,
                "bm25_score": fc.bm25_score,
                "vector_rank": fc.vector_rank,
                "vector_score": fc.vector_score,
                "rrf_score": fc.rrf_score,
                "fused_rank": fc.fused_rank,
                "deduped_into_group": fc.deduped_into_group,
            }
            for fc in result.fused_candidates
        ],
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "parent_id": c.parent_id,
                "source_id": c.source_id,
                "source_title": c.source_title,
                "source_kind": c.source_kind,
                "source_url": c.source_url,
                "index_version": c.index_version,
                "page": c.page,
                "heading_path": c.heading_path,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "text": c.text,
                "matched_text": c.matched_text,
                "expanded": c.expanded,
                "score": c.score,
                "rank": c.rank,
                "bm25_rank": c.bm25_rank,
                "bm25_score": c.bm25_score,
                "vector_rank": c.vector_rank,
                "vector_score": c.vector_score,
                "rrf_score": c.rrf_score,
            }
            for c in result.chunks
        ],
    }


@router.post("/api/retrieval")
async def debug_retrieval(
    body: RetrievalRequest,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Owner-scoped hybrid retrieval debug endpoint returning scores and RRF fusion trace."""
    current = _require_user(request, user)
    locale = request_locale(request)

    query = body.query.strip()
    if not query:
        raise HTTPException(422, detail=translate("retrieval.error.empty_query", locale))

    if ProjectRepository(db, current.id).get(body.project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    emb_provider = resolve_user_embedding_provider(
        db,
        current.id,
        request.app.state.secrets,
        transport=_provider_transport(request),
    )

    result = await retrieve(
        db,
        request.app.state.engine,
        owner_id=current.id,
        project_id=body.project_id,
        query=query,
        embedding_provider=emb_provider,
        top_k=body.top_k,
        candidates=body.candidates,
        rrf_k=body.rrf_k,
        parent_expansion=body.parent_expansion,
        dedupe_by_parent=body.dedupe_by_parent,
    )
    return serialize_retrieval_result(result)
