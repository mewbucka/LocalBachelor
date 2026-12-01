"""Owner-scoped jobs API (architecture §10, §11, §12; roadmap 3.5)."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import Job, User
from app.repositories.jobs import JobRepository

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def _job_dict(job: Job) -> dict[str, object]:
    try:
        payload: object = json.loads(job.payload) if job.payload else {}
    except ValueError:
        payload = {}
    return {
        "id": job.id,
        "kind": job.kind,
        "payload": payload,
        "state": job.state,
        "attempt_id": job.attempt_id,
        "attempts": job.attempts,
        "max_retries": job.max_retries,
        "error": job.error,
        "progress_stage": job.progress_stage,
        "progress_current": job.progress_current,
        "progress_total": job.progress_total,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
    }


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


@router.get("")
def list_jobs(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List the caller's own jobs."""
    current = _require_user(request, user)
    return [_job_dict(j) for j in JobRepository(db, current.id).list()]


@router.post("/{job_id}/cancel")
def cancel_job(
    job_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Cancel one of the caller's own jobs (queued immediately; processing cooperatively)."""
    current = _require_user(request, user)
    job = JobRepository(db, current.id).cancel(job_id)
    if job is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    return _job_dict(job)
