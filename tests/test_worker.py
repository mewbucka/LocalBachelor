"""Ingestion worker & job lifecycle tests (roadmap 3.5, architecture §10, §11).

Covers:
- atomic claim via attempt_token (no double processing, stale token no-op);
- attempt_id / attempts increments and max_retries cap (no infinite retry);
- immediate cancel for queued jobs and cooperative cancel for processing jobs;
- runtime owner_id re-check (inactive user / cross-tenant source -> controlled failure);
- MANDATORY crash-recovery test: simulated crash mid-indexing -> restart reclaim ->
  clean recovery, no double processing, no infinite retry;
- FastAPI lifespan worker startup/shutdown and owner-scoped /api/jobs endpoints.
"""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.config import load_settings
from app.core.csrf import CSRF_COOKIE
from app.db.engine import create_session_factory, init_engine
from app.main import create_app
from app.models import Base, Job, Project, Source
from app.repositories.jobs import JobRepository
from app.repositories.users import UserRepository
from app.services.worker import IngestionWorker, JobContext
from tests.conftest import stamp_alembic_head


@pytest.fixture()
def db_env(config_file):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    session_factory = create_session_factory(engine)
    session = session_factory()
    try:
        users = UserRepository(session, None)
        alice = users.create("alice", "alice-pass", role="user")
        bob = users.create("bob", "bob-pass", role="user")
        admin = users.create("admin", "admin-pass", role="admin")
        p_alice = Project(owner_id=alice.id, name="Alice Proj")
        p_bob = Project(owner_id=bob.id, name="Bob Proj")
        session.add_all([p_alice, p_bob])
        session.flush()
        s_alice = Source(
            project_id=p_alice.id,
            owner_id=alice.id,
            kind="file",
            title="a.txt",
            file_sha256="a" * 64,
            content_sha256="a" * 64,
            parser_version="txt-1",
        )
        s_bob = Source(
            project_id=p_bob.id,
            owner_id=bob.id,
            kind="file",
            title="b.txt",
            file_sha256="b" * 64,
            content_sha256="b" * 64,
            parser_version="txt-1",
        )
        session.add_all([s_alice, s_bob])
        session.commit()
        ids = {
            "alice_id": alice.id,
            "bob_id": bob.id,
            "admin_id": admin.id,
            "alice_source_id": s_alice.id,
            "bob_source_id": s_bob.id,
        }
    finally:
        session.close()
    try:
        yield session_factory, ids
    finally:
        engine.dispose()


def _wait_for_state(
    session_factory, job_id: int, target_states: set[str], timeout: float = 5.0
) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = session_factory()
        try:
            job = s.get(Job, job_id)
            if job is not None and job.state in target_states:
                return job
        finally:
            s.close()
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach {target_states} within {timeout}s")


def test_atomic_claim_no_double_processing_and_stale_token_noop(db_env):
    sf, ids = db_env
    s = sf()
    job = JobRepository(s, ids["alice_id"]).enqueue("test.echo", {"v": 1})
    s.commit()
    job_id = job.id
    s.close()

    # Two concurrent claimers compete for the same queued job: exactly ONE wins.
    claimed: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def claimer() -> None:
        sess = sf()
        try:
            barrier.wait()
            got = JobRepository(sess, None).claim_next_worker()
            sess.commit()
            if got is not None and got.attempt_token is not None:
                with lock:
                    claimed.append(got.attempt_token)
        finally:
            sess.close()

    t1 = threading.Thread(target=claimer)
    t2 = threading.Thread(target=claimer)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert len(claimed) == 1
    real_token = claimed[0]

    # A stale/forged token cannot complete or fail the job.
    s = sf()
    try:
        repo = JobRepository(s, None)
        assert repo.complete_worker(job_id, "wrong-token") is False
        assert repo.fail_worker(job_id, "wrong-token", "boom") is None
        assert repo.complete_worker(job_id, real_token) is True
        s.commit()
        done_job = s.get(Job, job_id)
        assert done_job is not None and done_job.state == "done"
        assert done_job.attempt_id == 1
        assert done_job.attempts == 1
    finally:
        s.close()


def test_max_retries_caps_failures_no_infinite_retry(db_env):
    sf, ids = db_env
    s = sf()
    job = JobRepository(s, ids["alice_id"]).enqueue("test.flaky", {}, max_retries=2)
    s.commit()
    job_id = job.id
    s.close()

    seen_attempts: list[int] = []
    worker = IngestionWorker(sf, poll_interval=0.02)

    def failing_handler(ctx: JobContext) -> None:
        seen_attempts.append(ctx.attempt_id)
        raise RuntimeError("transient embedding timeout")

    worker.register_handler("test.flaky", failing_handler)

    # Attempt 1 fails -> re-queued.
    assert worker.run_one() is True
    s = sf()
    j1 = s.get(Job, job_id)
    assert j1 is not None and j1.state == "queued" and j1.attempts == 1
    s.close()

    # Attempt 2 fails -> terminal failed (max_retries=2 reached).
    assert worker.run_one() is True
    s = sf()
    j2 = s.get(Job, job_id)
    assert j2 is not None and j2.state == "failed" and j2.attempts == 2
    assert j2.finished_at is not None
    assert "transient embedding timeout" in (j2.error or "")
    s.close()

    # Attempt 3 must NOT happen (no infinite retry).
    assert worker.run_one() is False
    assert seen_attempts == [1, 2]


def test_cancel_queued_immediately_and_processing_cooperatively(db_env):
    sf, ids = db_env
    # 1) Queued job cancelled immediately -> never claimed.
    s = sf()
    j_queued = JobRepository(s, ids["alice_id"]).enqueue("test.work", {})
    s.commit()
    cancelled = JobRepository(s, ids["alice_id"]).cancel(j_queued.id)
    s.commit()
    assert cancelled is not None and cancelled.state == "cancelled"
    s.close()

    worker = IngestionWorker(sf, poll_interval=0.02)
    ran_ids: list[int] = []
    worker.register_handler("test.work", lambda ctx: ran_ids.append(ctx.job_id))
    assert worker.run_one() is False
    assert ran_ids == []

    # 2) Processing job cancelled cooperatively at checkpoint.
    entered = threading.Event()
    proceed = threading.Event()
    checkpoint_reached_after_cancel = threading.Event()

    def slow_handler(ctx: JobContext) -> None:
        entered.set()
        proceed.wait(timeout=5.0)
        ctx.check_cancelled()  # must raise JobCancelledError
        checkpoint_reached_after_cancel.set()

    worker.register_handler("test.slow", slow_handler)
    s = sf()
    j_proc = JobRepository(s, ids["alice_id"]).enqueue("test.slow", {})
    s.commit()
    proc_id = j_proc.id
    s.close()

    worker.start()
    try:
        worker.notify()
        assert entered.wait(timeout=5.0)
        s = sf()
        JobRepository(s, ids["alice_id"]).cancel(proc_id)
        s.commit()
        s.close()
        proceed.set()
        final = _wait_for_state(sf, proc_id, {"cancelled"})
        assert final.state == "cancelled"
        assert not checkpoint_reached_after_cancel.is_set()
    finally:
        worker.stop()


def test_runtime_owner_recheck_blocks_cross_tenant_and_deactivated_user(db_env):
    sf, ids = db_env
    ran: list[int] = []
    worker = IngestionWorker(sf, poll_interval=0.02)
    worker.register_handler("source.index", lambda ctx: ran.append(ctx.job_id))

    # Case 1: Alice enqueues a job referencing Bob's source_id -> controlled failure!
    s = sf()
    bad_job = JobRepository(s, ids["alice_id"]).enqueue(
        "source.index", {"source_id": ids["bob_source_id"]}, max_retries=3
    )
    s.commit()
    bad_id = bad_job.id
    s.close()

    assert worker.run_one() is True
    assert ran == []
    s = sf()
    j = s.get(Job, bad_id)
    assert j is not None and j.state == "failed" and j.attempts == 1
    assert "does not exist in tenant" in (j.error or "")
    s.close()

    # Case 2: Alice owns her source, but is deactivated before execution -> controlled failure!
    s = sf()
    deact_job = JobRepository(s, ids["alice_id"]).enqueue(
        "source.index", {"source_id": ids["alice_source_id"]}, max_retries=3
    )
    UserRepository(s, ids["admin_id"]).set_active_admin(ids["alice_id"], False)
    s.commit()
    deact_id = deact_job.id
    s.close()

    assert worker.run_one() is True
    assert ran == []
    s = sf()
    j2 = s.get(Job, deact_id)
    assert j2 is not None and j2.state == "failed" and j2.attempts == 1
    assert "inactive" in (j2.error or "")
    s.close()


def test_simulated_crash_mid_indexing_recovers_cleanly_on_restart(db_env):
    """MANDATORY TEST (architecture §10): kill/crash mid-indexing -> restart reclaim ->
    clean recovery with new attempt_id/token, no double processing, no infinite retry.
    """
    sf, ids = db_env
    s = sf()
    # Job 1: max_retries=2, crashes on attempt 1 -> should be reclaimed and succeed on attempt 2.
    j_recover = JobRepository(s, ids["alice_id"]).enqueue(
        "source.index", {"source_id": ids["alice_source_id"]}, max_retries=2
    )
    # Job 2: max_retries=1, crashes on attempt 1 -> retries exhausted -> terminal failed on reclaim.
    j_exhaust = JobRepository(s, ids["bob_id"]).enqueue(
        "source.index", {"source_id": ids["bob_source_id"]}, max_retries=1
    )
    s.commit()
    recover_id, exhaust_id = j_recover.id, j_exhaust.id
    s.close()

    # Simulate process #1 claiming both jobs and crashing before completing either!
    s = sf()
    c1 = JobRepository(s, None).claim_next_worker()
    c2 = JobRepository(s, None).claim_next_worker()
    s.commit()
    assert c1 is not None and c1.id == recover_id and c1.state == "processing"
    assert c2 is not None and c2.id == exhaust_id and c2.state == "processing"
    crashed_token = c1.attempt_token
    assert crashed_token is not None
    s.close()

    # Process #2 starts a fresh IngestionWorker -> startup reclaim runs automatically.
    executed: list[tuple[int, int, str]] = []
    worker2 = IngestionWorker(sf, poll_interval=0.02)
    worker2.register_handler(
        "source.index",
        lambda ctx: executed.append((ctx.job_id, ctx.attempt_id, ctx.attempt_token)),
    )
    worker2.start()
    try:
        done = _wait_for_state(sf, recover_id, {"done"})
        failed = _wait_for_state(sf, exhaust_id, {"failed"})
    finally:
        worker2.stop()

    # Verify clean recovery:
    assert done.state == "done"
    assert done.attempt_id == 2
    assert done.attempts == 2
    assert len(executed) == 1
    assert executed[0][0] == recover_id
    assert executed[0][1] == 2
    assert executed[0][2] != crashed_token  # fresh attempt_token

    # Stale crashed worker token cannot overwrite completed state.
    s = sf()
    assert JobRepository(s, None).fail_worker(recover_id, crashed_token, "ghost") is None
    assert s.get(Job, recover_id).state == "done"  # type: ignore[union-attr]
    s.close()

    # Exhausted job moved cleanly to terminal failed (no infinite retry).
    assert failed.state == "failed"
    assert failed.attempts == 1
    assert "Max retries exhausted" in (failed.error or "")


def test_api_jobs_lifespan_worker_and_tenant_isolation(config_file):
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    stamp_alembic_head(app.state.engine)
    s = app.state.session_factory()
    users = UserRepository(s, None)
    alice = users.create("alice", "alice-pass", role="user")
    bob = users.create("bob", "bob-pass", role="user")
    s.commit()
    alice_id, bob_id = alice.id, bob.id
    s.close()

    with TestClient(app) as client:
        assert app.state.worker.is_running is True

        # Anonymous -> 401.
        assert client.get("/api/jobs").status_code == 401
        assert client.post("/api/jobs/1/cancel").status_code == 401

        # Seed a job for Bob directly (unregistered kind won't run if we enqueue after pause,
        # or test with a job whose state is already terminal/queued).
        sess = app.state.session_factory()
        bob_job = JobRepository(sess, bob_id).enqueue("noop.test", {})
        alice_job = JobRepository(sess, alice_id).enqueue("noop.test", {})
        sess.commit()
        bob_job_id, alice_job_id = bob_job.id, alice_job.id
        sess.close()

        # Login as Alice -> sees only Alice's job, cannot cancel Bob's (404), CSRF enforced.
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
        csrf = client.cookies[CSRF_COOKIE]
        listed = client.get("/api/jobs").json()
        assert [j["id"] for j in listed] == [alice_job_id]
        assert client.post(f"/api/jobs/{alice_job_id}/cancel").status_code == 403
        assert (
            client.post(
                f"/api/jobs/{bob_job_id}/cancel", headers={"X-CSRF-Token": csrf}
            ).status_code
            == 404
        )
        res = client.post(
            f"/api/jobs/{alice_job_id}/cancel", headers={"X-CSRF-Token": csrf}
        )
        assert res.status_code == 200
        assert res.json()["id"] == alice_job_id

    # After TestClient exit (lifespan shutdown), worker thread is cleanly stopped.
    assert app.state.worker.is_running is False
