"""In-process DB-backed ingestion worker (architecture §10, §11; roadmap 3.5).

Single background daemon thread started in FastAPI lifespan:
- Reclaims stale ``processing`` jobs on startup (re-queue or controlled fail).
- Claims queued jobs atomically with ``attempt_token`` (no double processing).
- Re-verifies ``owner_id`` (active user + target source/project ownership) at
  execution time before running any handler (architecture §11).
- Supports cooperative cancellation via ``JobContext.check_cancelled()``.
- Enforces ``max_retries`` on failure (never retries infinitely).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.models import Job, Project, Source, User
from app.repositories.jobs import JobRepository
from app.services.index_lifecycle import reclaim_stale_builds_and_gc

logger = logging.getLogger(__name__)


class JobCancelledError(RuntimeError):
    """Raised at a cooperative checkpoint when a processing job was cancelled."""


class JobFatalError(RuntimeError):
    """Non-retryable controlled failure (moves job directly to ``failed``)."""


class OwnerVerificationError(JobFatalError):
    """Runtime ``owner_id`` / tenant ownership re-check failed (architecture §11)."""


@dataclass(frozen=True)
class JobContext:
    """Execution context passed to a registered job handler."""

    job_id: int
    owner_id: int
    kind: str
    attempt_id: int
    attempt_token: str
    payload: dict[str, Any]
    session_factory: sessionmaker[Session]

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelledError` if this attempt was cancelled or superseded."""
        session = self.session_factory()
        try:
            active = JobRepository(session, None).is_active_attempt_worker(
                self.job_id, self.attempt_token
            )
        finally:
            session.close()
        if not active:
            raise JobCancelledError(f"Job {self.job_id} attempt {self.attempt_id} cancelled")

    def update_progress(
        self,
        stage: str,
        current: int | None = None,
        total: int | None = None,
    ) -> None:
        """Record stage/item progress in a quick isolated transaction (never held during HTTP)."""
        session = self.session_factory()
        try:
            JobRepository(session, None).update_progress_worker(
                self.job_id,
                self.attempt_token,
                stage=stage,
                current=current,
                total=total,
            )
            session.commit()
        except Exception:
            session.rollback()
            logger.debug(
                "failed to persist job progress",
                extra={"job_id": self.job_id, "stage": stage},
            )
        finally:
            session.close()


JobHandler = Callable[[JobContext], None]


def verify_job_owner(session: Session, owner_id: int, payload: dict[str, Any]) -> None:
    """Re-verify at execution time that the job's owner and target entity are valid.

    Architecture §10 & §11:
    - The owning user must exist and still be active.
    - If the payload references ``source_id``, that source must exist and belong
      to ``owner_id`` (and its project must belong to ``owner_id``).
    - If the payload references ``project_id``, that project must exist and
      belong to ``owner_id``.
    """
    user = session.get(User, owner_id)
    if user is None or not user.active:
        raise OwnerVerificationError(f"Job owner {owner_id} is missing or inactive")

    source_id = payload.get("source_id")
    if source_id is not None:
        if isinstance(source_id, bool) or not isinstance(source_id, int):
            raise OwnerVerificationError("Invalid source_id in job payload")
        source = session.get(Source, source_id)
        if source is None or source.owner_id != owner_id:
            raise OwnerVerificationError(
                f"Source {source_id} does not exist in tenant {owner_id}"
            )
        project = session.get(Project, source.project_id)
        if project is None or project.owner_id != owner_id:
            raise OwnerVerificationError(
                f"Project {source.project_id} for source {source_id} does not belong to {owner_id}"
            )

    project_id = payload.get("project_id")
    if project_id is not None:
        if isinstance(project_id, bool) or not isinstance(project_id, int):
            raise OwnerVerificationError("Invalid project_id in job payload")
        project = session.get(Project, project_id)
        if project is None or project.owner_id != owner_id:
            raise OwnerVerificationError(
                f"Project {project_id} does not exist in tenant {owner_id}"
            )


class IngestionWorker:
    """Single-thread DB-backed job worker."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        poll_interval: float = 0.5,
    ) -> None:
        self._session_factory = session_factory
        self._poll_interval = poll_interval
        self._handlers: dict[str, JobHandler] = {}
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def register_handler(self, kind: str, handler: JobHandler) -> None:
        """Register the execution handler for job ``kind``."""
        self._handlers[kind] = handler

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def notify(self) -> None:
        """Wake the worker loop immediately when new work is queued."""
        self._wake_event.set()

    def reclaim_stale_jobs(self) -> tuple[int, int]:
        """Run startup reclaim for jobs stranded in ``processing``."""
        session = self._session_factory()
        try:
            requeued, failed = JobRepository(session, None).reclaim_stale_processing_worker()
            session.commit()
            if requeued or failed:
                logger.warning(
                    "reclaimed stale processing jobs on startup",
                    extra={"requeued": requeued, "failed": failed},
                )
            return requeued, failed
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def start(self) -> None:
        """Reclaim stale jobs & partial index builds, then start the worker thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self.reclaim_stale_jobs()
            reclaim_stale_builds_and_gc(self._session_factory)
            self._thread = threading.Thread(
                target=self._loop,
                name="lb-ingestion-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the worker to stop and wait for the thread to exit."""
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._stop_event.set()
            self._wake_event.set()
        thread.join(timeout=timeout)
        with self._lock:
            if not thread.is_alive():
                self._thread = None

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                processed = self.run_one()
            except Exception:
                logger.exception("unexpected error in ingestion worker loop")
                processed = False
            if processed:
                continue
            self._wake_event.wait(timeout=self._poll_interval)
            self._wake_event.clear()

    def _claim_job(self) -> Job | None:
        session = self._session_factory()
        try:
            job = JobRepository(session, None).claim_next_worker()
            session.commit()
            return job
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _finish_job(self, job_id: int, token: str) -> bool:
        session = self._session_factory()
        try:
            ok = JobRepository(session, None).complete_worker(job_id, token)
            session.commit()
            return ok
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def _fail_job(self, job_id: int, token: str, error: str, *, retryable: bool) -> str | None:
        session = self._session_factory()
        try:
            state = JobRepository(session, None).fail_worker(
                job_id, token, error, retryable=retryable
            )
            session.commit()
            return state
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def run_one(self) -> bool:
        """Claim and execute at most one queued job. Returns True if a job was claimed."""
        job = self._claim_job()
        if job is None:
            return False

        assert job.attempt_token is not None
        token = job.attempt_token
        try:
            raw_payload = json.loads(job.payload or "{}")
            if not isinstance(raw_payload, dict):
                raise JobFatalError("Job payload must be a JSON object")
        except JobFatalError as exc:
            self._fail_job(job.id, token, str(exc), retryable=False)
            return True
        except ValueError as exc:
            self._fail_job(job.id, token, f"Malformed job payload JSON: {exc}", retryable=False)
            return True

        # Runtime owner_id re-check (architecture §10, §11).
        session = self._session_factory()
        try:
            verify_job_owner(session, job.owner_id, raw_payload)
        except OwnerVerificationError as exc:
            logger.warning(
                "job owner verification failed",
                extra={"job_id": job.id, "owner_id": job.owner_id, "reason": str(exc)},
            )
            self._fail_job(job.id, token, str(exc), retryable=False)
            return True
        finally:
            session.close()

        handler = self._handlers.get(job.kind)
        if handler is None:
            self._fail_job(
                job.id, token, f"No handler registered for job kind {job.kind!r}", retryable=False
            )
            return True

        ctx = JobContext(
            job_id=job.id,
            owner_id=job.owner_id,
            kind=job.kind,
            attempt_id=job.attempt_id,
            attempt_token=token,
            payload=raw_payload,
            session_factory=self._session_factory,
        )

        try:
            ctx.check_cancelled()
            handler(ctx)
            ctx.check_cancelled()
        except JobCancelledError:
            logger.info("job cancelled cooperatively", extra={"job_id": job.id})
            return True
        except JobFatalError as exc:
            logger.warning(
                "job failed permanently",
                extra={"job_id": job.id, "kind": job.kind, "reason": str(exc)},
            )
            self._fail_job(job.id, token, str(exc), retryable=False)
            return True
        except Exception as exc:
            logger.exception(
                "job execution failed",
                extra={"job_id": job.id, "kind": job.kind, "attempt_id": job.attempt_id},
            )
            self._fail_job(job.id, token, str(exc), retryable=True)
            return True

        self._finish_job(job.id, token)
        return True
