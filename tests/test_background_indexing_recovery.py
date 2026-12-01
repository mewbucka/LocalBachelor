"""Tests for Commit 3: non-blocking background indexing, restart recovery, and non-reloading UI."""

from __future__ import annotations

import hashlib
import json
import threading
import time

import httpx
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, IndexBuild, Job, Source
from app.models.base import utc_now_iso
from app.repositories.jobs import JobRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _wait_for_source_status(
    client: TestClient,
    project_id: int,
    source_id: int,
    target_status: str,
    *,
    timeout: float = 8.0,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        items = client.get(f"/api/projects/{project_id}/sources").json()
        for src in items:
            if src["id"] == source_id and src["status"] == target_status:
                return src
        time.sleep(0.05)
    raise AssertionError(f"Source {source_id} did not reach {target_status!r} within {timeout}s")


def test_upload_url_and_reindex_return_immediately_queued_while_worker_blocks_on_http(
    config_file,
) -> None:
    """Upload, URL add, and reindex return immediately without waiting for slow embeddings."""
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    embed_entered = threading.Event()
    embed_release = threading.Event()

    def slow_embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        embed_entered.set()
        embed_release.wait(timeout=5.0)
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    app.state.provider_transport = httpx.MockTransport(slow_embed_handler)
    app.state.url_fetch_resolver = lambda _host, _port: ["93.184.216.34"]
    app.state.url_fetch_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=(
                b"<!doctype html><html><body><article>"
                b"<h1>Async Test</h1><p>Carpathian research article body text.</p>"
                b"</article></body></html>"
            ),
        )
    )

    s = app.state.session_factory()
    try:
        users = UserRepository(s, None)
        admin = users.create("admin", "admin-pass-1", role="admin")
        users.create("alice", "alice-pass-1", role="user")
        srepo = SettingsRepository(s, None, actor=admin, secrets=app.state.secrets)
        srepo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        srepo.set("embedding_model_id", "bge-slow.gguf")
        s.commit()
    finally:
        s.close()

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        csrf = client.cookies[CSRF_COOKIE]
        pid = client.post(
            "/api/projects", json={"name": "Async Indexing"}, headers={"X-CSRF-Token": csrf}
        ).json()["id"]

        # 1. File upload returns immediately in `queued` state even while embedding HTTP is blocked!
        t0 = time.monotonic()
        up = client.post(
            f"/api/projects/{pid}/sources/upload",
            files={"file": ("slow.md", b"# Slow Doc\n\nContent to index.", "text/markdown")},
            headers={"X-CSRF-Token": csrf},
        )
        assert time.monotonic() - t0 < 2.0
        assert up.status_code == 201
        up_data = up.json()
        assert up_data["status"] == "queued"
        assert up_data["job_id"] > 0
        assert up_data["progress"]["stage"] == "queued"
        sid_file = up_data["id"]

        # Wait until worker thread enters embedding HTTP; verify /api/runs/active shows project!
        assert embed_entered.wait(timeout=5.0)
        active = client.get("/api/runs/active").json()
        assert pid in active["project_ids"]

        # 2. While embedding HTTP is blocked, another SQLite write (URL add) succeeds immediately!
        t1 = time.monotonic()
        url_res = client.post(
            f"/api/projects/{pid}/sources/url",
            json={"url": "https://example.org/article"},
            headers={"X-CSRF-Token": csrf},
        )
        assert time.monotonic() - t1 < 2.0
        assert url_res.status_code == 201
        url_data = url_res.json()
        assert url_data["status"] == "queued"
        assert url_data["job_id"] > 0
        sid_url = url_data["id"]

        # Release the embedding gate -> both sources finish cleanly!
        embed_release.set()
        _wait_for_source_status(client, pid, sid_file, "ready")
        _wait_for_source_status(client, pid, sid_url, "ready")

        # Once all sources are ready, /api/runs/active clears the project indicator.
        active_after = client.get("/api/runs/active").json()
        assert pid not in active_after["project_ids"]

        # 3. Reindex returns 202 immediately with queued status & progress.
        reidx = client.post(
            f"/api/sources/{sid_file}/reindex", headers={"X-CSRF-Token": csrf}
        )
        assert reidx.status_code == 202
        reidx_body = reidx.json()
        assert reidx_body["status"] == "queued"
        assert reidx_body["progress"]["stage"] == "queued"
        _wait_for_source_status(client, pid, sid_file, "ready")


def test_startup_recovery_resets_stuck_indexing_sources_and_reenqueues(config_file) -> None:
    """FastAPI lifespan startup automatically recovers sources left stuck in `indexing`."""
    # Phase 1: seed DB simulating an unexpected crash mid-indexing (two cases + exhausted cap).
    app1 = create_app(config_file)
    Base.metadata.create_all(app1.state.engine)
    ensure_virtual_tables(app1.state.engine)
    stamp_alembic_head(app1.state.engine)

    data_dir = app1.state.settings.resolved_data_dir
    files_map: dict[str, tuple[str, str]] = {}
    for name, body in (
        ("crashed_with_job.md", b"# Crashed Job\n\nRecovered via processing job reclaim."),
        ("orphan_stuck.md", b"# Orphan Stuck\n\nRecovered by re-enqueueing missing job."),
        ("exhausted.md", b"# Exhausted\n\nShould not retry infinitely."),
    ):
        rel = f"uploads/recovery/{name}"
        full = data_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(body)
        files_map[name] = (rel, hashlib.sha256(body).hexdigest())

    s = app1.state.session_factory()
    try:
        users = UserRepository(s, None)
        admin = users.create("admin", "admin-pass-1", role="admin")
        alice = users.create("alice", "alice-pass-1", role="user")
        srepo = SettingsRepository(s, None, actor=admin, secrets=app1.state.secrets)
        srepo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        srepo.set("embedding_model_id", "bge-recover.gguf")

        proj = ProjectRepository(s, alice.id).create("Recovery Project")
        src_repo = SourceRepository(s, alice.id)

        # Case A: stuck in `indexing` with a `processing` job (attempts=1 < max_retries=3)
        # AND a stranded `building` IndexBuild with partial chunk row.
        rel_a, sha_a = files_map["crashed_with_job.md"]
        src_a = src_repo.create(
            project_id=proj.id,
            kind="file",
            title="crashed_with_job.md",
            file_path=rel_a,
            file_sha256=sha_a,
            content_sha256=sha_a,
            status="indexing",
        )
        now = utc_now_iso()
        s.add(
            IndexBuild(
                source_id=src_a.id,
                index_version=1,
                embedding_model_id="bge-recover.gguf",
                embedding_dim=4,
                embedding_prefix_query="",
                embedding_prefix_passage="",
                chunk_config_version=1,
                parser_version="md-1",
                file_sha256=sha_a,
                state="building",
                created_at=now,
            )
        )
        s.add(
            Chunk(
                source_id=src_a.id,
                owner_id=alice.id,
                parent_id=None,
                index_version=1,
                file_sha256=sha_a,
                parser_version="md-1",
                chunk_config_version=1,
                embedding_model_id="bge-recover.gguf",
                embedding_dim=4,
                lang="en",
                page=1,
                char_start=0,
                char_end=10,
                token_count=5,
                heading_path="1",
                text="partial v1",
            )
        )
        j_a = JobRepository(s, alice.id).enqueue(
            "source.index", {"source_id": src_a.id}, max_retries=3
        )
        j_a.state = "processing"
        j_a.attempts = 1
        j_a.attempt_id = 1
        j_a.attempt_token = "crashed-token-a"

        # Case B: stuck in `indexing` with NO job row at all (orphaned status).
        rel_b, sha_b = files_map["orphan_stuck.md"]
        src_b = src_repo.create(
            project_id=proj.id,
            kind="file",
            title="orphan_stuck.md",
            file_path=rel_b,
            file_sha256=sha_b,
            content_sha256=sha_b,
            status="indexing",
        )

        # Case C: stuck in `indexing` whose processing job already exhausted max_retries=1.
        rel_c, sha_c = files_map["exhausted.md"]
        src_c = src_repo.create(
            project_id=proj.id,
            kind="file",
            title="exhausted.md",
            file_path=rel_c,
            file_sha256=sha_c,
            content_sha256=sha_c,
            status="indexing",
        )
        j_c = JobRepository(s, alice.id).enqueue(
            "source.index", {"source_id": src_c.id}, max_retries=1
        )
        j_c.state = "processing"
        j_c.attempts = 1
        j_c.attempt_id = 1
        j_c.attempt_token = "crashed-token-c"

        s.commit()
        pid, sid_a, sid_b, sid_c, jid_c = proj.id, src_a.id, src_b.id, src_c.id, j_c.id
    finally:
        s.close()
        app1.state.engine.dispose()

    # Phase 2: restart the FastAPI app -> lifespan runs startup recovery automatically!
    app2 = create_app(config_file)

    def ok_embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    app2.state.provider_transport = httpx.MockTransport(ok_embed_handler)

    with TestClient(app2) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # Both Case A (reclaimed job) and Case B (re-enqueued orphan) automatically reach `ready`!
        ready_a = _wait_for_source_status(client, pid, sid_a, "ready")
        ready_b = _wait_for_source_status(client, pid, sid_b, "ready")
        assert ready_a["active_index_version"] == 2  # v1 abandoned & GC'd, v2 active
        assert ready_a["chunk_count"] >= 1
        assert ready_b["active_index_version"] == 1
        assert ready_b["chunk_count"] >= 1

        # Case C stays failed (no infinite retry loop).
        s2 = app2.state.session_factory()
        try:
            ref_c = s2.get(Source, sid_c)
            ref_jc = s2.get(Job, jid_c)
            assert ref_c is not None and ref_c.status == "failed"
            assert ref_jc is not None and ref_jc.state == "failed"
            # Stranded v1 build for src_a was abandoned and its partial chunk was purged!
            v1_build = s2.scalar(
                select(IndexBuild).where(
                    IndexBuild.source_id == sid_a, IndexBuild.index_version == 1
                )
            )
            assert v1_build is not None and v1_build.state == "abandoned"
            v1_chunks = list(
                s2.scalars(select(Chunk).where(Chunk.source_id == sid_a, Chunk.index_version == 1))
            )
            assert v1_chunks == []
        finally:
            s2.close()


def test_frontend_non_reloading_source_forms_and_sidebar_indexing_indicator(config_file) -> None:
    """Verify project workspace uses non-reloading fetch for sources and renders sidebar dot."""
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    s = app.state.session_factory()
    try:
        alice = UserRepository(s, None).create("alice", "alice-pass-1", role="user", lang="en")
        bob = UserRepository(s, None).create("bob", "bob-pass-1", role="user", lang="uk")
        p_alice = ProjectRepository(s, alice.id).create("EN Proj")
        p_bob = ProjectRepository(s, bob.id).create("UK Проєкт")
        s.commit()
        pid_a, pid_b = p_alice.id, p_bob.id
    finally:
        s.close()

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_en = client.get(f"/projects/{pid_a}").text
        assert "lb-project-activity-dot" in html_en
        assert "upsertSourceCard" in html_en
        assert "notifySidebarRuns" in html_en
        assert "Indexing sources in background" in html_en
        # Only project rename uses reload; upload/URL/reindex/delete never reload the page.
        sources_script_idx = html_en.index("Sources DOM helpers")
        sources_script_end = html_en.index("</script>", sources_script_idx)
        sources_script_part = html_en[sources_script_idx:sources_script_end]
        assert "window.location.reload()" not in sources_script_part

        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        html_uk = client.get(f"/projects/{pid_b}").text
        assert "lb-project-activity-dot" in html_uk
        assert "Індексація джерел у фоні" in html_uk
