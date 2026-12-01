"""Tests for Commit 2: live document embedding & ingestion progress indicator."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import httpx
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from alembic import command
from app.config import load_settings
from app.core.csrf import CSRF_COOKIE
from app.core.secrets import SecretsBox
from app.db.engine import build_engine, create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Job, Project
from app.providers.embeddings import OpenAICompatibleEmbeddingProvider
from app.repositories.jobs import JobRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.indexer import index_source, make_source_index_handler
from app.services.worker import IngestionWorker
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def test_alembic_0006_job_progress_columns_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "job_progress.db"
    repo_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    cfg.set_section_option("app", "app_config", str(tmp_path / "missing.yaml"))

    command.upgrade(cfg, "0006")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("jobs")}
        assert {"progress_stage", "progress_current", "progress_total"} <= cols
    finally:
        engine.dispose()

    command.downgrade(cfg, "0005")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("jobs")}
        assert "progress_stage" not in cols
        assert "progress_current" not in cols
        assert "progress_total" not in cols
    finally:
        engine.dispose()

    command.upgrade(cfg, "0006")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("jobs")}
        assert {"progress_stage", "progress_current", "progress_total"} <= cols
    finally:
        engine.dispose()


def test_indexer_reports_all_stages_and_per_batch_progress_without_db_lock(config_file) -> None:
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    box = SecretsBox(settings.settings_key)

    # Create a multi-section document that yields >= 4 leaf chunks so batch_size=2 runs >= 2 calls.
    raw_md = (
        "# Wildlife Report\n\n"
        + "\n\n".join(
            f"## Section {i}\n" + (f"Detailed wildlife observation number {i}. " * 14)
            for i in range(1, 6)
        )
    ).encode("utf-8")
    rel_file = "uploads/wildlife.md"
    full_file = settings.resolved_data_dir / rel_file
    full_file.parent.mkdir(parents=True, exist_ok=True)
    full_file.write_bytes(raw_md)
    sha = hashlib.sha256(raw_md).hexdigest()

    sess = sf()
    try:
        alice = UserRepository(sess, None).create("alice", "alice-pass-1", role="user")
        proj = ProjectRepository(sess, alice.id).create("Wildlife")
        src = SourceRepository(sess, alice.id).create(
            project_id=proj.id,
            kind="file",
            title="wildlife.md",
            file_path=rel_file,
            file_sha256=sha,
            content_sha256=sha,
        )
        sess.commit()
        alice_id, src_id = alice.id, src.id
    finally:
        sess.close()

    progress_log: list[tuple[str, int | None, int | None]] = []
    batch_count = 0
    concurrent_write_ok = False

    def embed_handler(request: httpx.Request) -> httpx.Response:
        nonlocal batch_count, concurrent_write_ok
        batch_count += 1
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        # Verify NO SQLite write lock is held while HTTP embedding call is in flight!
        s_conc = sf()
        try:
            s_conc.add(Project(owner_id=alice_id, name=f"Write During Batch {batch_count}"))
            s_conc.commit()
            concurrent_write_ok = True
        finally:
            s_conc.close()
        data = [{"index": i, "embedding": [1.0, 0.5, 0.25, 0.0]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    try:
        provider = OpenAICompatibleEmbeddingProvider(
            "http://127.0.0.1:8081/v1",
            "bge-test.gguf",
            dim=4,
            batch_size=2,
            transport=httpx.MockTransport(embed_handler),
        )
        res = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=provider,
            on_progress=lambda stage, cur, tot: progress_log.append((stage, cur, tot)),
        )
        assert concurrent_write_ok is True
        assert batch_count >= 2
        stages = [s for s, _, _ in progress_log]
        assert stages[0] == "extracting"
        assert stages[1] == "chunking"
        assert "embedding" in stages
        assert stages[-1] == "indexing"

        emb_updates = [(cur, tot) for s, cur, tot in progress_log if s == "embedding"]
        # Starts at 0 and increments per batch up to total leaf count.
        assert emb_updates[0] == (0, res.leaf_count)
        assert emb_updates[-1] == (res.leaf_count, res.leaf_count)
        assert len(emb_updates) >= 3  # 0 + at least 2 batches
    finally:
        engine.dispose()


def test_sources_api_exposes_live_progress_and_enforces_isolation(config_file) -> None:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    # Gate the second embedding batch so we can observe live progress via GET /sources!
    entered_second_batch = threading.Event()
    release_second_batch = threading.Event()
    call_counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_counter
        call_counter += 1
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        if call_counter == 2:
            entered_second_batch.set()
            release_second_batch.wait(timeout=10.0)
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    app.state.provider_transport = httpx.MockTransport(handler)

    # Seed users & embedding config (small chunk_target_tokens to produce multiple batches).
    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        admin = u_repo.create("admin", "admin-pass-1", role="admin")
        alice = u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        bob = u_repo.create("bob", "bob-pass-1", role="user", lang="uk")

        s_admin = SettingsRepository(session, None, actor=admin, secrets=app.state.secrets)
        s_admin.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        s_admin.set("embedding_model_id", "bge-test")
        s_admin.set("chunk_target_tokens", 100)
        s_admin.set("chunk_overlap_tokens", 10)
        session.commit()
        alice_id, bob_id = alice.id, bob.id
    finally:
        session.close()

    with TestClient(app) as client:
        # Stop background worker temporarily to verify queued + manual processing progress cleanly.
        app.state.worker.stop()

        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        csrf = _csrf(client)
        pid = client.post(
            "/api/projects", json={"name": "Live Progress"}, headers={"X-CSRF-Token": csrf}
        ).json()["id"]

        # Create a source directly + enqueue job, inspect queued state & project UI.
        raw_text = "\n\n".join(
            f"# Heading {i}\n" + ("Carpathian forest study details. " * 25) for i in range(1, 5)
        ).encode("utf-8")
        up = client.post(
            f"/api/projects/{pid}/sources/upload",
            files={"file": ("report.md", raw_text, "text/markdown")},
            headers={"X-CSRF-Token": csrf},
        )
        assert up.status_code == 201
        sid = up.json()["id"]
        job_id = up.json()["job_id"]

        # Queued source reports progress stage "queued" and renders progress bar in project.html.
        queued_list = client.get(f"/api/projects/{pid}/sources").json()
        assert queued_list[0]["status"] == "queued"
        assert queued_list[0]["progress"] == {
            "stage": "queued",
            "current": 0,
            "total": 0,
            "percent": 0,
        }
        page_html = client.get(f"/projects/{pid}").text
        assert "lb-source-progress" in page_html
        assert "pollSourcesProgress" in page_html
        assert "Queued…" in page_html

        # Simulate mid-embedding progress stored on the job row (14 / 33 -> 42%).
        s_upd = app.state.session_factory()
        try:
            job = s_upd.get(Job, job_id)
            assert job is not None
            job.state = "processing"
            job.progress_stage = "embedding"
            job.progress_current = 14
            job.progress_total = 33
            src_row = SourceRepository(s_upd, alice_id).get(sid)
            assert src_row is not None
            src_row.status = "indexing"
            s_upd.commit()
        finally:
            s_upd.close()

        mid_list = client.get(f"/api/projects/{pid}/sources").json()
        assert mid_list[0]["status"] == "indexing"
        assert mid_list[0]["progress"] == {
            "stage": "embedding",
            "current": 14,
            "total": 33,
            "percent": 42,
        }
        mid_html = client.get(f"/projects/{pid}").text
        assert "Embedding: 14 / 33 (42%)" in mid_html

        # Tenant isolation: Bob cannot see Alice's project sources or job progress.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        assert client.get(f"/api/projects/{pid}/sources").status_code == 404
        assert bob_id != alice_id

        # Now reset job to queued and run through a real worker cycle to completion.
        s_reset = app.state.session_factory()
        try:
            job = s_reset.get(Job, job_id)
            assert job is not None
            job.state = "queued"
            job.attempt_token = None
            s_reset.commit()
        finally:
            s_reset.close()

        worker = IngestionWorker(app.state.session_factory)
        worker.register_handler(
            "source.index",
            make_source_index_handler(
                engine=app.state.engine,
                session_factory=app.state.session_factory,
                data_dir=app.state.settings.resolved_data_dir,
                secrets=app.state.secrets,
                get_transport=lambda: app.state.provider_transport,
            ),
        )
        release_second_batch.set()
        assert worker.run_one() is True

        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        done_list = client.get(f"/api/projects/{pid}/sources").json()
        assert done_list[0]["status"] == "ready"
        assert done_list[0]["progress"] is None
        assert done_list[0]["chunk_count"] >= 2

        # Job row retains final progress metadata in /api/jobs.
        jobs = client.get("/api/jobs").json()
        matched_job = next(j for j in jobs if j["id"] == job_id)
        assert matched_job["state"] == "done"
        assert matched_job["progress_stage"] == "indexing"
        assert matched_job["progress_current"] == matched_job["progress_total"]

        # Verify JobRepository.list_active_for_sources respects owner scoping directly.
        s_iso = app.state.session_factory()
        try:
            assert JobRepository(s_iso, bob_id).list_active_for_sources([sid]) == {}
        finally:
            s_iso.close()
