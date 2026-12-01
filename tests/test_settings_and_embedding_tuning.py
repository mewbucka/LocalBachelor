"""Tests for Commit 1: embedding batch/timeout tuning and expanded Settings organization."""

from __future__ import annotations

import asyncio
import hashlib
import json

import httpx
from fastapi.testclient import TestClient

from app.config import load_settings
from app.core.csrf import CSRF_COOKIE
from app.core.secrets import SecretsBox
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, IndexBuild
from app.models.base import utc_now_iso
from app.providers.chat import ChatMessage
from app.providers.embeddings import (
    GoogleGeminiEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from app.providers.factory import build_chat_provider, build_embedding_provider
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.indexer import index_source
from app.services.retrieval import retrieve
from tests.conftest import stamp_alembic_head


def _login(client: TestClient, username: str, password: str) -> str:
    client.cookies.clear()
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return client.cookies[CSRF_COOKIE]


def test_embedding_defaults_and_factory_batch_timeout_wiring() -> None:
    oai = OpenAICompatibleEmbeddingProvider("http://127.0.0.1:8081/v1", "emb.gguf")
    assert oai._batch_size == 8
    assert oai._timeout == 300.0
    client = oai._make_client(timeout=oai._timeout)
    assert client.timeout.read == 300.0
    assert client.timeout.connect == 10.0

    goog = GoogleGeminiEmbeddingProvider("https://generativelanguage.googleapis.com/v1beta", "emb")
    assert goog._batch_size == 8
    assert goog._timeout == 300.0
    g_client = goog._make_client(timeout=goog._timeout)
    assert g_client.timeout.read == 300.0
    assert g_client.timeout.connect == 10.0

    built_oai = build_embedding_provider(
        {
            "embedding_provider": "openai_compatible",
            "embedding_base_url": "http://127.0.0.1:8081/v1",
            "embedding_model_id": "emb.gguf",
            "embedding_batch_size": 4,
            "embedding_timeout_s": 600,
        }
    )
    assert isinstance(built_oai, OpenAICompatibleEmbeddingProvider)
    assert built_oai._batch_size == 4
    assert built_oai._timeout == 600.0

    built_google = build_embedding_provider(
        {
            "embedding_provider": "google",
            "embedding_model_id": "text-embedding-004",
            "embedding_batch_size": 6,
            "embedding_timeout_s": 420,
        }
    )
    assert isinstance(built_google, GoogleGeminiEmbeddingProvider)
    assert built_google._batch_size == 6
    assert built_google._timeout == 420.0


def test_indexer_uses_configured_embedding_batch_size(config_file) -> None:
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    box = SecretsBox(settings.settings_key)

    sections = "\n\n".join(
        f"## Section {i}\n" + (f"Detailed research note paragraph {i}. " * 45)
        for i in range(1, 8)
    )
    raw_md = f"# Large Study\n\n{sections}\n".encode()
    rel_file = "uploads/study.md"
    full_file = settings.resolved_data_dir / rel_file
    full_file.parent.mkdir(parents=True, exist_ok=True)
    full_file.write_bytes(raw_md)
    sha = hashlib.sha256(raw_md).hexdigest()

    sess = sf()
    try:
        alice = UserRepository(sess, None).create("alice", "alice-pass", role="user")
        srepo = SettingsRepository(sess, alice.id, actor=alice, secrets=box)
        srepo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        srepo.set("embedding_model_id", "bge-cpu.gguf")
        srepo.set("embedding_batch_size", 3)
        srepo.set("embedding_timeout_s", 450)
        proj = ProjectRepository(sess, alice.id).create("CPU Server")
        src = SourceRepository(sess, alice.id).create(
            project_id=proj.id,
            kind="file",
            title="study.md",
            file_path=rel_file,
            file_sha256=sha,
            content_sha256=sha,
        )
        sess.commit()
        alice_id, src_id = alice.id, src.id
    finally:
        sess.close()

    batch_sizes_seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        batch_sizes_seen.append(len(batch))
        data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    try:
        res = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            transport=httpx.MockTransport(handler),
        )
        assert res.leaf_count >= 4
        assert batch_sizes_seen
        assert max(batch_sizes_seen) <= 3
    finally:
        engine.dispose()


def test_chat_temperature_and_max_output_tokens_forwarded_to_all_adapters() -> None:
    msgs = [ChatMessage(role="user", content="Hi")]

    # 1. OpenAI-compatible
    oai_bodies: list[dict[str, object]] = []

    def oai_handler(req: httpx.Request) -> httpx.Response:
        oai_bodies.append(json.loads(req.content.decode("utf-8")))
        sse = (
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    oai = build_chat_provider(
        {
            "chat_provider": "openai_compatible",
            "chat_base_url": "http://127.0.0.1:8080/v1",
            "chat_model_id": "qwen",
            "chat_temperature": 0.9,
            "chat_max_output_tokens": 2048,
        },
        transport=httpx.MockTransport(oai_handler),
    )

    # 2. Anthropic
    ant_bodies: list[dict[str, object]] = []

    def ant_handler(req: httpx.Request) -> httpx.Response:
        ant_bodies.append(json.loads(req.content.decode("utf-8")))
        sse = (
            'event: content_block_delta\ndata: {"type":"content_block_delta",'
            '"delta":{"type":"text_delta","text":"ok"}}\n\n'
            'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    ant = build_chat_provider(
        {
            "chat_provider": "anthropic",
            "chat_model_id": "claude-sonnet-4-5",
            "chat_api_key": "sk-ant",
            "chat_temperature": 0.7,
            "chat_max_output_tokens": 3072,
        },
        transport=httpx.MockTransport(ant_handler),
    )

    # 3. Google Gemini
    goog_bodies: list[dict[str, object]] = []

    def goog_handler(req: httpx.Request) -> httpx.Response:
        goog_bodies.append(json.loads(req.content.decode("utf-8")))
        sse = (
            'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},'
            '"finishReason":"STOP"}]}\n\n'
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode()
        )

    goog = build_chat_provider(
        {
            "chat_provider": "google",
            "chat_model_id": "gemini-2.5-flash",
            "chat_api_key": "goog-key",
            "chat_temperature": 0.6,
            "chat_max_output_tokens": 1536,
        },
        transport=httpx.MockTransport(goog_handler),
    )

    async def _run_all() -> None:
        for prov in (oai, ant, goog):
            async for _ev in prov.stream(msgs):
                pass

    asyncio.run(_run_all())

    assert oai_bodies[0]["temperature"] == 0.9
    assert oai_bodies[0]["max_tokens"] == 2048
    assert ant_bodies[0]["temperature"] == 0.7
    assert ant_bodies[0]["max_tokens"] == 3072
    assert goog_bodies[0]["generationConfig"] == {
        "temperature": 0.6,
        "maxOutputTokens": 1536,
        "thinkingConfig": {"includeThoughts": True},
    }


def test_retrieval_respects_user_candidates_and_parent_expansion_settings(config_file) -> None:
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)

    sess = sf()
    try:
        alice = UserRepository(sess, None).create("alice", "alice-pass", role="user")
        proj = ProjectRepository(sess, alice.id).create("Retrieval Settings")
        src = SourceRepository(sess, alice.id).create(
            project_id=proj.id, kind="file", title="notes.md"
        )
        parent = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=None,
            index_version=1,
            file_sha256="sha",
            parser_version="md-1",
            chunk_config_version=1,
            embedding_model_id="emb",
            embedding_dim=4,
            lang="en",
            page=1,
            char_start=0,
            char_end=120,
            token_count=30,
            heading_path="1",
            text="PARENT CONTEXT: Brown bears hibernate in mountain dens during winter.",
        )
        sess.add(parent)
        sess.flush()
        child = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=parent.id,
            index_version=1,
            file_sha256="sha",
            parser_version="md-1",
            chunk_config_version=1,
            embedding_model_id="emb",
            embedding_dim=4,
            lang="en",
            page=1,
            char_start=16,
            char_end=68,
            token_count=12,
            heading_path="1",
            text="Brown bears hibernate in mountain dens during winter.",
        )
        sess.add(child)
        sess.flush()
        conn = sess.connection()
        upsert_fts_rows(conn, [FtsRecord(child.id, src.id, alice.id, 1, "1", child.text)])
        store = SQLiteVecStore(engine, dim=4, ensure_table=False)
        store.upsert([VectorRecord(child.id, [1.0, 0.0, 0.0, 0.0], src.id, alice.id, 1)], conn=conn)
        now = utc_now_iso()
        sess.add(
            IndexBuild(
                source_id=src.id,
                index_version=1,
                embedding_model_id="emb",
                embedding_dim=4,
                embedding_prefix_query="",
                embedding_prefix_passage="",
                chunk_config_version=1,
                parser_version="md-1",
                file_sha256="sha",
                state="active",
                created_at=now,
                finished_at=now,
            )
        )
        src.active_index_version = 1
        src.status = "ready"

        srepo = SettingsRepository(sess, alice.id, actor=alice)
        srepo.set("retrieval_candidates", 25)
        srepo.set("parent_chunk_expansion", False)
        sess.commit()

        res_disabled = asyncio.run(
            retrieve(
                sess,
                engine,
                owner_id=alice.id,
                project_id=proj.id,
                query="hibernate",
                query_vector=[1.0, 0.0, 0.0, 0.0],
            )
        )
        assert res_disabled.candidates == 25
        assert len(res_disabled.chunks) == 1
        assert res_disabled.chunks[0].expanded is False
        assert res_disabled.chunks[0].text == child.text

        srepo.set("parent_chunk_expansion", True)
        sess.commit()

        res_enabled = asyncio.run(
            retrieve(
                sess,
                engine,
                owner_id=alice.id,
                project_id=proj.id,
                query="hibernate",
                query_vector=[1.0, 0.0, 0.0, 0.0],
            )
        )
        assert len(res_enabled.chunks) == 1
        assert res_enabled.chunks[0].expanded is True
        assert res_enabled.chunks[0].text == parent.text
    finally:
        sess.close()
        engine.dispose()


def test_new_settings_personal_override_admin_default_reset_and_project_ui(config_file) -> None:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    sess = app.state.session_factory()
    try:
        users = UserRepository(sess, None)
        users.create("admin", "admin-pass", role="admin")
        alice = users.create("alice", "alice-pass", role="user")
        proj = ProjectRepository(sess, alice.id).create("UI Prefs")
        sess.commit()
        pid = proj.id
    finally:
        sess.close()

    with TestClient(app) as client:
        # Admin sets shared defaults for new keys.
        admin_csrf = _login(client, "admin", "admin-pass")
        r_admin = client.put(
            "/api/settings/defaults",
            json={
                "chat_temperature": 0.6,
                "chat_max_output_tokens": 8192,
                "embedding_batch_size": 4,
                "embedding_timeout_s": 420,
                "retrieval_candidates": 20,
                "parent_chunk_expansion": False,
                "default_chat_mode": "sources_only",
                "show_telemetry_footer": False,
            },
            headers={"X-CSRF-Token": admin_csrf},
        )
        assert r_admin.status_code == 200

        # Alice inherits admin defaults and sees them reflected on /projects/{id}.
        alice_csrf = _login(client, "alice", "alice-pass")
        eff = client.get("/api/settings").json()
        assert eff["chat_temperature"] == {"value": 0.6, "source": "admin_default"}
        assert eff["parent_chunk_expansion"] == {"value": False, "source": "admin_default"}
        assert eff["default_chat_mode"] == {"value": "sources_only", "source": "admin_default"}
        assert eff["show_telemetry_footer"] == {"value": False, "source": "admin_default"}

        html = client.get(f"/projects/{pid}").text
        assert 'data-default-mode="sources_only"' in html
        assert 'data-show-telemetry="false"' in html

        # Alice overrides personally, then resets back to admin_default.
        r_ov = client.put(
            "/api/settings",
            json={
                "chat_temperature": 1.1,
                "default_chat_mode": "assisted",
                "show_telemetry_footer": True,
            },
            headers={"X-CSRF-Token": alice_csrf},
        )
        assert r_ov.status_code == 200

        html2 = client.get(f"/projects/{pid}").text
        assert 'data-default-mode="assisted"' in html2
        assert 'data-show-telemetry="true"' in html2

        r_reset = client.delete(
            "/api/settings/chat_temperature", headers={"X-CSRF-Token": alice_csrf}
        )
        assert r_reset.status_code == 200
        assert r_reset.json() == {
            "key": "chat_temperature",
            "value": 0.6,
            "source": "admin_default",
        }
