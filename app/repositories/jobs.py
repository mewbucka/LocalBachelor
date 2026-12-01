"""JobRepository: owner-scoped job queue persistence (architecture §10, §11; roadmap 3.5).

Tenant-facing methods (``enqueue``, ``list``, ``get``, ``cancel``) bind to
``owner_id`` and route every query through :meth:`TenantScopedRepository._scoped`.
Worker-plane methods (``*_worker``) operate on the shared queue using atomic
conditional SQL updates keyed by ``attempt_token`` (preventing double
processing and stale-attempt writes).
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models import Job
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

TERMINAL_JOB_STATES: frozenset[str] = frozenset({"done", "failed", "cancelled"})

#: Default retry cap per job kind (architecture §10).
DEFAULT_MAX_RETRIES: dict[str, int] = {
    "source.index": 3,
}


class JobRepository(TenantScopedRepository):
    """Owner-scoped repository + atomic worker queue operations for :class:`Job`."""

    model = Job
    tenant_column = Job.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    # -- tenant-scoped API ---------------------------------------------------

    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        max_retries: int | None = None,
    ) -> Job:
        """Enqueue a new job owned by the bound tenant."""
        self._require_bound()
        assert self._owner_id is not None
        retries = max_retries if max_retries is not None else DEFAULT_MAX_RETRIES.get(kind, 3)
        if retries < 1:
            raise ValueError("max_retries must be >= 1")
        job = Job(
            owner_id=self._owner_id,
            kind=kind,
            payload=json.dumps(payload, separators=(",", ":")),
            state="queued",
            attempt_id=0,
            attempt_token=None,
            attempts=0,
            max_retries=retries,
        )
        self._session.add(job)
        self._session.flush()
        return job

    def list(self, *, limit: int = 50) -> list[Job]:
        """List the bound owner's jobs (newest first)."""
        self._require_bound()
        stmt = (
            self._scoped(select(Job))
            .order_by(Job.created_at.desc(), Job.id.desc())
            .limit(max(1, min(limit, 200)))
        )
        return list(self._session.scalars(stmt))

    def get(self, job_id: int) -> Job | None:
        """Fetch one job owned by the bound tenant, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Job).where(Job.id == job_id))
        return self._session.scalar(stmt)

    def cancel(self, job_id: int) -> Job | None:
        """Cancel a job belonging to the bound tenant.

        - ``queued`` -> ``cancelled`` immediately (never claimed).
        - ``processing`` -> ``cancelled`` cooperatively: clears ``attempt_token``
          so the worker's next checkpoint aborts and any in-flight completion is
          rejected as stale.
        - Terminal states remain unchanged.
        """
        self._require_bound()
        job = self.get(job_id)
        if job is None:
            return None
        if job.state in TERMINAL_JOB_STATES:
            return job
        now = utc_now_iso()
        self._session.execute(
            update(Job)
            .where(
                Job.id == job.id,
                Job.owner_id == self._owner_id,
                Job.state.in_(("queued", "processing")),
            )
            .values(state="cancelled", attempt_token=None, finished_at=now)
        )
        self._session.flush()
        self._session.refresh(job)
        return job

    def list_active_for_sources(self, source_ids: Sequence[int]) -> dict[int, Job]:
        """Return the latest active (``queued``/``processing``) ``source.index`` job per source."""
        self._require_bound()
        wanted = set(source_ids)
        if not wanted:
            return {}
        stmt = (
            self._scoped(
                select(Job).where(
                    Job.kind == "source.index",
                    Job.state.in_(("queued", "processing")),
                )
            )
            .order_by(Job.id.desc())
        )
        mapping: dict[int, Job] = {}
        for job in self._session.scalars(stmt):
            try:
                payload = json.loads(job.payload or "{}")
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            sid = payload.get("source_id")
            if isinstance(sid, int) and not isinstance(sid, bool) and sid in wanted:
                if sid not in mapping:
                    mapping[sid] = job
        return mapping

    # -- worker-plane queue operations (architecture §10) --------------------

    def claim_next_worker(self) -> Job | None:
        """Atomically claim the oldest ``queued`` job using a fresh ``attempt_token``.

        Uses a conditional ``UPDATE ... WHERE id = :id AND state = 'queued'``
        so at most one claimer can win a queued job.
        """
        candidate_id = self._session.scalar(
            select(Job.id)
            .where(Job.state == "queued")
            .order_by(Job.created_at.asc(), Job.id.asc())
            .limit(1)
        )
        if candidate_id is None:
            return None

        token = secrets.token_hex(32)
        now = utc_now_iso()
        result = self._session.execute(
            update(Job)
            .where(Job.id == candidate_id, Job.state == "queued")
            .values(
                state="processing",
                attempt_id=Job.attempts + 1,
                attempts=Job.attempts + 1,
                attempt_token=token,
                started_at=now,
                error=None,
                progress_stage=None,
                progress_current=None,
                progress_total=None,
            )
        )
        if getattr(result, "rowcount", 0) != 1:
            return None
        self._session.flush()
        return self._session.get(Job, candidate_id)

    def update_progress_worker(
        self,
        job_id: int,
        attempt_token: str,
        *,
        stage: str,
        current: int | None = None,
        total: int | None = None,
    ) -> bool:
        """Update progress fields for an active attempt conditioned on ``attempt_token``."""
        result = self._session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.state == "processing",
                Job.attempt_token == attempt_token,
            )
            .values(
                progress_stage=stage,
                progress_current=current,
                progress_total=total,
            )
        )
        self._session.flush()
        return getattr(result, "rowcount", 0) == 1

    def is_active_attempt_worker(self, job_id: int, attempt_token: str) -> bool:
        """True iff ``job_id`` is still ``processing`` under ``attempt_token``."""
        found = self._session.scalar(
            select(Job.id).where(
                Job.id == job_id,
                Job.state == "processing",
                Job.attempt_token == attempt_token,
            )
        )
        return found is not None

    def complete_worker(self, job_id: int, attempt_token: str) -> bool:
        """Mark a claimed job ``done`` iff ``attempt_token`` still matches."""
        now = utc_now_iso()
        result = self._session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.state == "processing",
                Job.attempt_token == attempt_token,
            )
            .values(state="done", attempt_token=None, finished_at=now, error=None)
        )
        self._session.flush()
        return getattr(result, "rowcount", 0) == 1

    def fail_worker(
        self,
        job_id: int,
        attempt_token: str,
        error: str,
        *,
        retryable: bool = True,
    ) -> str | None:
        """Record a failed attempt conditioned on ``attempt_token``.

        Re-queues the job if ``retryable`` and ``attempts < max_retries``;
        otherwise moves it to terminal ``failed``. Returns the new state
        (``"queued"`` or ``"failed"``), or ``None`` if the token was stale.
        """
        job = self._session.scalar(
            select(Job).where(
                Job.id == job_id,
                Job.state == "processing",
                Job.attempt_token == attempt_token,
            )
        )
        if job is None:
            return None

        err_msg = error[:2000]
        if retryable and job.attempts < job.max_retries:
            new_state = "queued"
            values: dict[str, Any] = {
                "state": new_state,
                "attempt_token": None,
                "error": err_msg,
            }
        else:
            new_state = "failed"
            values = {
                "state": new_state,
                "attempt_token": None,
                "error": err_msg,
                "finished_at": utc_now_iso(),
            }

        result = self._session.execute(
            update(Job)
            .where(
                Job.id == job_id,
                Job.state == "processing",
                Job.attempt_token == attempt_token,
            )
            .values(**values)
        )
        self._session.flush()
        return new_state if getattr(result, "rowcount", 0) == 1 else None

    def reclaim_stale_processing_worker(self) -> tuple[int, int]:
        """Reclaim jobs left in ``processing`` after an unclean process exit.

        - ``attempts < max_retries`` -> re-queued (``queued``) for a fresh attempt;
        - ``attempts >= max_retries`` -> terminal ``failed`` (no infinite retry).
        Returns ``(requeued_count, failed_count)``.
        """
        stale = list(self._session.scalars(select(Job).where(Job.state == "processing")))
        requeued = 0
        failed = 0
        now = utc_now_iso()
        for job in stale:
            if job.attempts < job.max_retries:
                job.state = "queued"
                job.attempt_token = None
                job.progress_stage = None
                job.progress_current = None
                job.progress_total = None
                job.error = "Reclaimed after worker restart"
                requeued += 1
            else:
                job.state = "failed"
                job.attempt_token = None
                job.error = "Max retries exhausted after worker restart"
                job.finished_at = now
                failed += 1
        if stale:
            self._session.flush()
        return requeued, failed
