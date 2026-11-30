"""Sources upload/URL/reindex/delete/chunks API & UI tests (roadmap 3.7, Open Decision #8)."""

from __future__ import annotations

import json
import time

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _mock_embed_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        data = [
            {"index": i, "embedding": [float(i + 1), 1.0, 0.5, 0.25]}
            for i in range(len(batch))
        ]
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


@pytest.fixture()
def app(config_file) -> FastAPI:
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    ensure_virtual_tables(application.state.engine)
    stamp_alembic_head(application.state.engine)
    application.state.provider_transport = _mock_embed_transport()

    session = application.state.session_factory()
    try:
        users = UserRepository(session, None)
        admin = users.create("admin", "admin-pass", role="admin")
        users.create("alice", "alice-pass", role="user")
        users.create("bob", "bob-pass", role="user", lang="uk")
        # Configure shared admin-default embedding provider so uploaded sources index cleanly.
        srepo = SettingsRepository(session, None, actor=admin, secrets=application.state.secrets)
        srepo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        srepo.set("embedding_model_id", "bge-test.gguf")
        session.commit()
    finally:
        session.close()
    return application


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def _login(client: TestClient, username: str, password: str) -> str:
    client.cookies.clear()
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return client.cookies[CSRF_COOKIE]


def _wait_source_ready(client: TestClient, project_id: int, source_id: int, *, min_ver: int = 1):
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        sources = client.get(f"/api/projects/{project_id}/sources").json()
        for src in sources:
            if (
                src["id"] == source_id
                and src["status"] == "ready"
                and (src["active_index_version"] or 0) >= min_ver
            ):
                return src
        time.sleep(0.05)
    raise AssertionError(f"Source {source_id} did not become ready (v>={min_ver}) in time")


def test_multipart_csrf_header_only_and_max_upload_size(client, app):
    """Open Decision #8: multipart uploads require X-CSRF-Token header (never form field)
    and enforce max upload size without buffering huge bodies in middleware.
    """
    csrf = _login(client, "alice", "alice-pass")
    pid = client.post(
        "/api/projects", json={"name": "Uploads"}, headers={"X-CSRF-Token": csrf}
    ).json()["id"]

    # Missing X-CSRF-Token header -> 403 even if csrf_token form field is supplied!
    no_hdr = client.post(
        f"/api/projects/{pid}/sources/upload",
        data={"csrf_token": csrf},
        files={"file": ("doc.txt", b"hello world", "text/plain")},
    )
    assert no_hdr.status_code == 403
    assert no_hdr.json()["error"] == "forbidden"

    # Oversized upload -> 413 payload_too_large (enforced via Content-Length & streaming).
    app.state.max_upload_bytes = 64
    too_big = client.post(
        f"/api/projects/{pid}/sources/upload",
        files={"file": ("big.txt", b"X" * 200, "text/plain")},
        headers={"X-CSRF-Token": csrf},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"] == "payload_too_large"

    # Unsupported extension -> 422.
    app.state.max_upload_bytes = 1024 * 1024
    bad_ext = client.post(
        f"/api/projects/{pid}/sources/upload",
        files={"file": ("archive.zip", b"PK\x03\x04", "application/zip")},
        headers={"X-CSRF-Token": csrf},
    )
    assert bad_ext.status_code == 422


def test_upload_index_chunks_viewer_reindex_delete_and_isolation(client):
    alice_csrf = _login(client, "alice", "alice-pass")
    pid = client.post(
        "/api/projects", json={"name": "Bear Research"}, headers={"X-CSRF-Token": alice_csrf}
    ).json()["id"]

    md_content = (
        b"# Bear Habitat\n\n"
        b"## 1. Forests\n"
        b"Brown bears roam the Ukrainian Carpathian mountain forests.\n\n"
        b"## 2. Diet\n"
        b"Bears forage for berries, nuts, and roots throughout the autumn.\n"
    )
    up = client.post(
        f"/api/projects/{pid}/sources/upload",
        files={"file": ("habitat.md", md_content, "text/markdown")},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert up.status_code == 201
    src = up.json()
    sid = src["id"]
    assert src["kind"] == "file"
    assert src["format"] == "md"
    assert src["job_id"] > 0

    ready = _wait_source_ready(client, pid, sid, min_ver=1)
    assert ready["page_count"] == 1
    assert ready["chunk_count"] >= 2
    assert ready["active_index_version"] == 1
    assert ready["re_index_required"] is False

    # Chunk list & chunk detail (for document viewer highlight).
    chunks = client.get(f"/api/sources/{sid}/chunks").json()
    assert len(chunks) == ready["chunk_count"]
    cid = chunks[0]["id"]
    detail = client.get(f"/api/sources/{sid}/chunks/{cid}").json()
    assert detail["id"] == cid
    assert detail["source_id"] == sid
    assert detail["index_version"] == 1
    hl = detail["context_text"][detail["highlight_start"] : detail["highlight_end"]]
    assert hl == detail["text"]

    # Project page renders Sources pane, status badges, page/chunk counts, and viewer.
    page = client.get(f"/projects/{pid}")
    assert page.status_code == 200
    assert "habitat.md" in page.text
    assert "Ready" in page.text
    assert 'id="lb-source-viewer"' in page.text
    assert 'id="lb-source-upload-form"' in page.text
    assert 'id="lb-source-url-form"' in page.text

    # Re-index triggers build v2.
    reidx = client.post(f"/api/sources/{sid}/reindex", headers={"X-CSRF-Token": alice_csrf})
    assert reidx.status_code == 202
    ready2 = _wait_source_ready(client, pid, sid, min_ver=2)
    assert ready2["active_index_version"] == 2

    # A≠B isolation: Bob cannot list, upload into, view chunks, reindex, or delete Alice's source.
    bob_csrf = _login(client, "bob", "bob-pass")
    assert client.get(f"/api/projects/{pid}/sources").status_code == 404
    assert (
        client.post(
            f"/api/projects/{pid}/sources/upload",
            files={"file": ("evil.txt", b"x", "text/plain")},
            headers={"X-CSRF-Token": bob_csrf},
        ).status_code
        == 404
    )
    assert client.get(f"/api/sources/{sid}/chunks").status_code == 404
    assert client.get(f"/api/sources/{sid}/chunks/{cid}").status_code == 404
    assert (
        client.post(f"/api/sources/{sid}/reindex", headers={"X-CSRF-Token": bob_csrf}).status_code
        == 404
    )
    assert (
        client.delete(f"/api/sources/{sid}", headers={"X-CSRF-Token": bob_csrf}).status_code == 404
    )

    # Bob's project page renders in Ukrainian.
    bob_pid = client.post(
        "/api/projects", json={"name": "Проєкт Боба"}, headers={"X-CSRF-Token": bob_csrf}
    ).json()["id"]
    bob_html = client.get(f"/projects/{bob_pid}").text
    assert "Завантажити" in bob_html
    assert "Перегляд документа" in bob_html

    # Alice deletes her own source cleanly.
    alice_csrf = _login(client, "alice", "alice-pass")
    deleted = client.delete(f"/api/sources/{sid}", headers={"X-CSRF-Token": alice_csrf})
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "id": sid}
    assert client.get(f"/api/projects/{pid}/sources").json() == []


def test_add_url_source_ssrf_block_and_dedupe(client, app):
    html_body = (
        b"<!doctype html><html><head><title>Bear News</title></head>"
        b"<body><article><h1>Bear News</h1>"
        b"<p>The Carpathian brown bear population grew steadily between 2014 and 2023.</p>"
        b"</article></body></html>"
    )
    app.state.url_fetch_resolver = lambda host, _port: (
        ["127.0.0.1"] if host == "internal.local" else ["93.184.216.34"]
    )
    app.state.url_fetch_transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200, headers={"Content-Type": "text/html; charset=utf-8"}, content=html_body
        )
    )

    csrf = _login(client, "alice", "alice-pass")
    pid = client.post(
        "/api/projects", json={"name": "Web Sources"}, headers={"X-CSRF-Token": csrf}
    ).json()["id"]

    # SSRF blocked -> 422.
    blocked = client.post(
        f"/api/projects/{pid}/sources/url",
        json={"url": "http://internal.local/secret"},
        headers={"X-CSRF-Token": csrf},
    )
    assert blocked.status_code == 422

    # First valid URL add -> 201, deduplicated=False.
    first = client.post(
        f"/api/projects/{pid}/sources/url",
        json={"url": "https://example.org/bears#top"},
        headers={"X-CSRF-Token": csrf},
    )
    assert first.status_code == 201
    d1 = first.json()
    assert d1["deduplicated"] is False
    assert d1["url"] == "https://example.org/bears"
    assert d1["retrieved_at"]

    # Second add of same URL + identical content -> 200, deduplicated=True, same source id!
    second = client.post(
        f"/api/projects/{pid}/sources/url",
        json={"url": "HTTPS://Example.ORG:443/bears#other"},
        headers={"X-CSRF-Token": csrf},
    )
    assert second.status_code == 200
    d2 = second.json()
    assert d2["deduplicated"] is True
    assert d2["id"] == d1["id"]

    ready = _wait_source_ready(client, pid, d1["id"], min_ver=1)
    assert ready["chunk_count"] >= 1
