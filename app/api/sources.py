"""Sources & Chunks API (architecture §5, §11, §12, §13, §17 #8; roadmap 3.7)."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.core.csrf import MAX_UPLOAD_BYTES
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import Chunk, IndexBuild, Job, Source, User
from app.repositories.chunks import ChunkRepository
from app.repositories.jobs import JobRepository
from app.repositories.projects import ProjectRepository
from app.repositories.sources import SourceRepository
from app.services.chunker import ChunkConfig
from app.services.extractors import (
    SUPPORTED_EXTENSIONS,
    UrlGuardError,
    default_dns_resolver,
    fetch_url_guarded,
    normalize_url_for_dedupe,
)
from app.services.indexer import resolve_user_embedding_provider

router = APIRouter(tags=["sources"])

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_UPLOAD_CHUNK_BYTES = 64 * 1024

_MIME_TO_EXT: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/markdown": ".md",
    "text/plain": ".txt",
    "text/html": ".html",
    "application/xhtml+xml": ".html",
}


class AddUrlPayload(BaseModel):
    url: str
    title: str | None = None


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


def _source_file_ext(source: Source) -> str:
    if source.kind == "url":
        if source.file_path:
            ext = Path(source.file_path).suffix.lower().lstrip(".")
            if ext and ext not in ("html", "htm"):
                return ext
        return "url"
    hint = source.file_path or source.title
    ext = Path(hint).suffix.lower().lstrip(".")
    return ext or "file"


def _is_reindex_required(
    db: Session,
    source: Source,
    *,
    current_chunk_version: int,
    current_emb_model: str,
    current_emb_dim: int,
    current_prefix_q: str,
    current_prefix_p: str,
) -> bool:
    """Check whether ``source``'s active index build disagrees with current settings (§5, §7)."""
    if source.active_index_version is None:
        return False
    build = db.scalar(
        select(IndexBuild).where(
            IndexBuild.source_id == source.id,
            IndexBuild.index_version == source.active_index_version,
        )
    )
    if build is None:
        return False
    if build.chunk_config_version != current_chunk_version:
        return True
    if current_emb_model and build.embedding_model_id != current_emb_model:
        return True
    if current_emb_dim > 0 and build.embedding_dim != current_emb_dim:
        return True
    if (
        build.embedding_prefix_query != current_prefix_q
        or build.embedding_prefix_passage != current_prefix_p
    ):
        return True
    return False


def _serialize_job_progress(src_status: str, job: Job | None) -> dict[str, object] | None:
    """Compute active ingestion progress payload ``{stage, current, total, percent}``."""
    if src_status not in ("queued", "indexing"):
        return None
    if job is None:
        stage = "queued" if src_status == "queued" else "extracting"
        return {"stage": stage, "current": 0, "total": 0, "percent": 0 if stage == "queued" else 10}

    stage = job.progress_stage or ("queued" if job.state == "queued" else "extracting")
    current = job.progress_current if job.progress_current is not None else 0
    total = job.progress_total if job.progress_total is not None else 0

    if stage == "queued":
        percent = 0
    elif stage == "extracting":
        percent = 10
    elif stage == "chunking":
        percent = 20
    elif stage == "embedding":
        percent = int(round((current / total) * 100)) if total > 0 else 0
        percent = max(0, min(100, percent))
    elif stage == "indexing":
        percent = 100 if (total > 0 and current >= total) else 95
    else:
        percent = 0

    return {
        "stage": stage,
        "current": current,
        "total": total,
        "percent": percent,
    }


def serialize_project_sources(
    request: Request,
    db: Session,
    user: User,
    sources: list[Source],
) -> list[dict[str, object]]:
    """Serialize sources with chunk counts, live ingestion progress, and badges."""
    chunk_counts = ChunkRepository(db, user.id).count_active_by_sources(sources)
    active_jobs = JobRepository(db, user.id).list_active_for_sources([s.id for s in sources])
    chunk_cfg = ChunkConfig.from_settings(db)
    emb = resolve_user_embedding_provider(db, user.id, request.app.state.secrets)

    result: list[dict[str, object]] = []
    for src in sources:
        reindex_req = _is_reindex_required(
            db,
            src,
            current_chunk_version=chunk_cfg.version,
            current_emb_model=emb.model_id,
            current_emb_dim=emb.dim,
            current_prefix_q=emb.prefix_query,
            current_prefix_p=emb.prefix_passage,
        )
        progress = _serialize_job_progress(src.status, active_jobs.get(src.id))
        result.append(
            {
                "id": src.id,
                "project_id": src.project_id,
                "kind": src.kind,
                "format": _source_file_ext(src),
                "title": src.title,
                "url": src.url,
                "retrieved_at": src.retrieved_at,
                "published_at": src.published_at,
                "status": src.status,
                "progress": progress,
                "page_count": src.page_count,
                "chunk_count": chunk_counts.get(src.id, 0),
                "active_index_version": src.active_index_version,
                "re_index_required": reindex_req,
                "error": src.error,
                "created_at": src.created_at,
                "updated_at": src.updated_at,
            }
        )
    return result


def _save_raw_bytes(
    data_dir: Path, owner_id: int, project_id: int, ext: str, data: bytes
) -> str:
    rel_dir = Path("uploads") / str(owner_id) / str(project_id)
    dest_dir = data_dir / rel_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_ext = _SAFE_STEM_RE.sub("", ext.lower())
    if not safe_ext.startswith("."):
        safe_ext = f".{safe_ext}"
    filename = f"{uuid.uuid4().hex}{safe_ext}"
    (dest_dir / filename).write_bytes(data)
    return (rel_dir / filename).as_posix()


def _infer_url_ext(url: str, content_type: str) -> str:
    mime = content_type.split(";", 1)[0].strip().lower()
    if mime in _MIME_TO_EXT:
        return _MIME_TO_EXT[mime]
    url_ext = Path(urlsplit(url).path).suffix.lower()
    if url_ext in SUPPORTED_EXTENSIONS:
        return url_ext
    return ".html"


def _chunk_summary(chunk: Chunk) -> dict[str, object]:
    preview = chunk.text[:180] + ("…" if len(chunk.text) > 180 else "")
    return {
        "id": chunk.id,
        "parent_id": chunk.parent_id,
        "index_version": chunk.index_version,
        "page": chunk.page,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "token_count": chunk.token_count,
        "heading_path": chunk.heading_path,
        "lang": chunk.lang,
        "preview": preview,
    }


@router.get("/api/projects/{project_id}/sources")
def list_project_sources(
    project_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List sources in caller's project with status, page/chunk counts, and badges."""
    current = _require_user(request, user)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    sources = SourceRepository(db, current.id).list_by_project(project_id)
    return serialize_project_sources(request, db, current, sources)


@router.post("/api/projects/{project_id}/sources/upload")
async def upload_source_file(
    project_id: int,
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Multipart file upload -> save raw file -> enqueue ``source.index`` job."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    raw_name = (file.filename or "").strip()
    ext = Path(raw_name).suffix.lower()
    if not raw_name or ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(422, detail=translate("sources.error.unsupported_type", locale))

    max_bytes = int(getattr(request.app.state, "max_upload_bytes", MAX_UPLOAD_BYTES))
    buf = bytearray()
    while True:
        piece = await file.read(_UPLOAD_CHUNK_BYTES)
        if not piece:
            break
        buf.extend(piece)
        if len(buf) > max_bytes:
            raise HTTPException(413, detail=translate("sources.error.too_large", locale))

    if not buf:
        raise HTTPException(422, detail=translate("sources.error.empty_file", locale))

    data = bytes(buf)
    sha = hashlib.sha256(data).hexdigest()
    rel_path = _save_raw_bytes(
        request.app.state.settings.resolved_data_dir, current.id, project_id, ext, data
    )
    source = SourceRepository(db, current.id).create(
        project_id=project_id,
        kind="file",
        title=Path(raw_name).name,
        file_path=rel_path,
        file_sha256=sha,
        content_sha256=sha,
        status="queued",
    )
    job = JobRepository(db, current.id).enqueue("source.index", {"source_id": source.id})
    db.commit()

    serialized = serialize_project_sources(request, db, current, [source])[0]
    serialized["job_id"] = job.id
    request.app.state.worker.notify()
    return JSONResponse(status_code=201, content=serialized)


@router.post("/api/projects/{project_id}/sources/url")
def add_source_url(
    project_id: int,
    body: AddUrlPayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Fetch a URL through the locked SSRF guard, dedupe, and enqueue indexing."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    resolver = getattr(request.app.state, "url_fetch_resolver", default_dns_resolver)
    transport = getattr(request.app.state, "url_fetch_transport", None)
    try:
        fetched = fetch_url_guarded(body.url, resolver=resolver, transport=transport)
    except UrlGuardError as exc:
        key = (
            "sources.error.url_blocked"
            if exc.code in ("blocked_scheme", "blocked_ip", "invalid_url")
            else "sources.error.url_fetch_failed"
        )
        raise HTTPException(422, detail=translate(key, locale)) from None

    norm_url = normalize_url_for_dedupe(fetched.final_url)
    src_repo = SourceRepository(db, current.id)
    existing = src_repo.find_by_url_and_hash(project_id, norm_url, fetched.content_sha256)
    if existing is not None:
        serialized = serialize_project_sources(request, db, current, [existing])[0]
        serialized["deduplicated"] = True
        return JSONResponse(status_code=200, content=serialized)

    ext = _infer_url_ext(fetched.final_url, fetched.content_type)
    rel_path = _save_raw_bytes(
        request.app.state.settings.resolved_data_dir,
        current.id,
        project_id,
        ext,
        fetched.body,
    )
    title = (body.title or "").strip() or norm_url
    source = src_repo.create(
        project_id=project_id,
        kind="url",
        title=title,
        url=norm_url,
        retrieved_at=fetched.retrieved_at,
        file_path=rel_path,
        file_sha256=fetched.content_sha256,
        content_sha256=fetched.content_sha256,
        status="queued",
    )
    job = JobRepository(db, current.id).enqueue("source.index", {"source_id": source.id})
    db.commit()

    serialized = serialize_project_sources(request, db, current, [source])[0]
    serialized["deduplicated"] = False
    serialized["job_id"] = job.id
    request.app.state.worker.notify()
    return JSONResponse(status_code=201, content=serialized)


@router.delete("/api/sources/{source_id}")
def delete_source(
    source_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete one owner-scoped source along with its chunks, vectors, FTS5, and raw file."""
    current = _require_user(request, user)
    repo = SourceRepository(db, current.id)
    source = repo.get(source_id)
    if source is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    raw_file = source.file_path
    repo.delete(source_id)
    db.commit()
    if raw_file:
        path = Path(raw_file)
        if not path.is_absolute():
            path = request.app.state.settings.resolved_data_dir / path
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return {"deleted": True, "id": source_id}


@router.post("/api/sources/{source_id}/reindex")
def reindex_source(
    source_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Enqueue a new index build for caller's source (old active version keeps serving)."""
    current = _require_user(request, user)
    repo = SourceRepository(db, current.id)
    source = repo.get(source_id)
    if source is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    repo.update_status(source.id, "queued", error=None)
    job = JobRepository(db, current.id).enqueue("source.index", {"source_id": source.id})
    db.commit()
    request.app.state.worker.notify()
    return JSONResponse(
        status_code=202,
        content={
            "source_id": source.id,
            "job_id": job.id,
            "status": "queued",
            "progress": {"stage": "queued", "current": 0, "total": 0, "percent": 0},
        },
    )


@router.get("/api/sources/{source_id}/chunks")
def list_source_chunks(
    source_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List active-version leaf chunks for caller's source."""
    current = _require_user(request, user)
    source = SourceRepository(db, current.id).get(source_id)
    if source is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    chunks = ChunkRepository(db, current.id).list_active_for_source(source, leaves_only=True)
    return [_chunk_summary(c) for c in chunks]


@router.get("/api/sources/{source_id}/chunks/{chunk_id}")
def get_source_chunk_detail(
    source_id: int,
    chunk_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Return full chunk detail + surrounding context & highlight offsets for viewer."""
    current = _require_user(request, user)
    source = SourceRepository(db, current.id).get(source_id)
    if source is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    chunk_repo = ChunkRepository(db, current.id)
    chunk = chunk_repo.get_for_source(source, chunk_id, active_only=True)
    if chunk is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))

    # Provide parent section text as surrounding context when available so the
    # viewer highlights the exact chunk span inside its heading section.
    context_text = chunk.text
    highlight_start = 0
    highlight_end = len(chunk.text)
    if chunk.parent_id is not None:
        parent = chunk_repo.get_for_source(source, chunk.parent_id, active_only=True)
        if parent is not None:
            rel_start = chunk.char_start - parent.char_start
            rel_end = chunk.char_end - parent.char_start
            if 0 <= rel_start <= rel_end <= len(parent.text):
                context_text = parent.text
                highlight_start = rel_start
                highlight_end = rel_end

    return {
        "id": chunk.id,
        "source_id": source.id,
        "source_title": source.title,
        "parent_id": chunk.parent_id,
        "index_version": chunk.index_version,
        "page": chunk.page,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "token_count": chunk.token_count,
        "heading_path": chunk.heading_path,
        "lang": chunk.lang,
        "text": chunk.text,
        "context_text": context_text,
        "highlight_start": highlight_start,
        "highlight_end": highlight_end,
    }
