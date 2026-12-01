"""Integration tests for POST /api/retrieval debug endpoint (architecture §12; roadmap 4.2)."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, IndexBuild
from app.models.base import utc_now_iso
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def _seed_retrieval_app(config_file) -> tuple[FastAPI, dict[str, int]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    def _embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data})

    app.state.provider_transport = httpx.MockTransport(_embed_handler)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        alice = u_repo.create("alice", "alice-pass", role="user")
        bob = u_repo.create("bob", "bob-pass", role="user", lang="uk")
        s_repo = SettingsRepository(session, alice.id, actor=alice, secrets=app.state.secrets)
        s_repo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        s_repo.set("embedding_model_id", "emb-test")
        s_repo.set("embedding_dim", 4)

        alice_proj = ProjectRepository(session, alice.id).create("Alice Bears")
        bob_proj = ProjectRepository(session, bob.id).create("Bob Secret")

        src = SourceRepository(session, alice.id).create(
            project_id=alice_proj.id, kind="file", title="monitoring.md"
        )
        # Seed active version 2 and inactive version 1 to confirm only active version appears.
        c_old = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=None,
            index_version=1,
            file_sha256="sha1",
            parser_version="md-v1",
            chunk_config_version=1,
            embedding_model_id="emb-test",
            embedding_dim=4,
            lang="en",
            page=1,
            char_start=0,
            char_end=45,
            token_count=20,
            heading_path="1. Old",
            text="Old version telemetry collars Carpathian bear.",
        )
        c_active = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=None,
            index_version=2,
            file_sha256="sha2",
            parser_version="md-v1",
            chunk_config_version=1,
            embedding_model_id="emb-test",
            embedding_dim=4,
            lang="en",
            page=2,
            char_start=0,
            char_end=58,
            token_count=25,
            heading_path="2. Methods",
            text="Active version satellite telemetry collars on 23 bears.",
        )
        session.add_all([c_old, c_active])
        session.flush()

        conn = session.connection()
        upsert_fts_rows(
            conn,
            [
                FtsRecord(
                    chunk_id=c_old.id,
                    source_id=src.id,
                    owner_id=alice.id,
                    index_version=1,
                    heading_path="1. Old",
                    text=c_old.text,
                ),
                FtsRecord(
                    chunk_id=c_active.id,
                    source_id=src.id,
                    owner_id=alice.id,
                    index_version=2,
                    heading_path="2. Methods",
                    text=c_active.text,
                ),
            ],
        )
        store = SQLiteVecStore(app.state.engine, dim=4, ensure_table=False)
        store.upsert(
            [
                VectorRecord(
                    chunk_id=c_old.id,
                    vector=[1.0, 0.0, 0.0, 0.0],
                    source_id=src.id,
                    owner_id=alice.id,
                    index_version=1,
                ),
                VectorRecord(
                    chunk_id=c_active.id,
                    vector=[1.0, 0.0, 0.0, 0.0],
                    source_id=src.id,
                    owner_id=alice.id,
                    index_version=2,
                ),
            ],
            conn=conn,
        )
        now = utc_now_iso()
        session.add(
            IndexBuild(
                source_id=src.id,
                index_version=2,
                embedding_model_id="emb-test",
                embedding_dim=4,
                embedding_prefix_query="",
                embedding_prefix_passage="",
                chunk_config_version=1,
                parser_version="md-v1",
                file_sha256="sha2",
                state="active",
                created_at=now,
                finished_at=now,
            )
        )
        src.active_index_version = 2
        src.status = "ready"
        session.commit()
        ids = {
            "alice_proj": alice_proj.id,
            "bob_proj": bob_proj.id,
            "src_id": src.id,
            "c_active": c_active.id,
        }
    finally:
        session.close()
    return app, ids


@pytest.fixture()
def seeded(config_file):
    app, ids = _seed_retrieval_app(config_file)
    with TestClient(app) as client:
        yield client, ids


def test_retrieval_requires_auth_and_csrf(seeded):
    client, ids = seeded
    anon = client.post("/api/retrieval", json={"project_id": ids["alice_proj"], "query": "bears"})
    assert anon.status_code == 401

    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    no_csrf = client.post(
        "/api/retrieval", json={"project_id": ids["alice_proj"], "query": "bears"}
    )
    assert no_csrf.status_code == 403


def test_retrieval_returns_bm25_vector_rrf_trace_and_active_version(seeded):
    client, ids = seeded
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    resp = client.post(
        "/api/retrieval",
        json={"project_id": ids["alice_proj"], "query": "telemetry collars"},
        headers={"X-CSRF-Token": _csrf(client)},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["vector_used"] is True
    assert data["rrf_k"] == 60
    assert data["index_versions"] == {str(ids["src_id"]): 2}
    assert len(data["bm25_hits"]) == 1
    assert data["bm25_hits"][0]["chunk_id"] == ids["c_active"]
    assert data["bm25_hits"][0]["index_version"] == 2
    assert len(data["vector_hits"]) == 1
    assert data["vector_hits"][0]["chunk_id"] == ids["c_active"]
    assert data["vector_hits"][0]["score"] == pytest.approx(1.0, abs=1e-4)
    assert len(data["fusion_trace"]) == 1
    assert data["fusion_trace"][0]["rrf_score"] == pytest.approx(2.0 / 61.0)
    assert len(data["chunks"]) == 1
    assert data["chunks"][0]["chunk_id"] == ids["c_active"]
    assert data["chunks"][0]["index_version"] == 2


def test_retrieval_owner_isolation_and_empty_query_validation(seeded):
    client, ids = seeded
    client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass"})

    # Bob cannot query Alice's project -> 404.
    cross = client.post(
        "/api/retrieval",
        json={"project_id": ids["alice_proj"], "query": "telemetry"},
        headers={"X-CSRF-Token": _csrf(client)},
    )
    assert cross.status_code == 404

    # Empty query -> localized 422 (Bob's locale is uk).
    empty = client.post(
        "/api/retrieval",
        json={"project_id": ids["bob_proj"], "query": "   "},
        headers={"X-CSRF-Token": _csrf(client)},
    )
    assert empty.status_code == 422
    assert empty.json()["detail"] == "Пошуковий запит не може бути порожнім"
