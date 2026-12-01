"""Chat pipeline, context budget, provenance v1, and SSE endpoint tests (roadmap 5.2)."""

from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, IndexBuild, Message
from app.models.base import utc_now_iso
from app.providers.common import estimate_tokens_fallback
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.chat import PROVENANCE_SCHEMA_VERSION, fit_chunks_and_history_to_budget
from app.services.retrieval import RetrievedChunk
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data.append(line.split(":", 1)[1].strip())
        elif line == "" and cur_event is not None:
            events.append((cur_event, json.loads("\n".join(cur_data))))
            cur_event = None
            cur_data = []
    return events


def _sse_chat_body(tokens: list[str], *, model: str = "qwen-test") -> bytes:
    lines: list[str] = []
    for tok in tokens:
        chunk = {"id": "chatcmpl-1", "model": model, "choices": [{"delta": {"content": tok}}]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    finish = {
        "id": "chatcmpl-1",
        "model": model,
        "choices": [{"delta": {}, "finish_reason": "stop"}],
    }
    lines.append(f"data: {json.dumps(finish)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _make_chunk(cid: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        parent_id=None,
        source_id=1,
        source_title="doc.md",
        source_kind="file",
        source_url=None,
        index_version=1,
        page=1,
        heading_path="1",
        char_start=0,
        char_end=len(text),
        text=text,
        matched_text=text,
        expanded=False,
        score=0.03,
        rank=cid,
        bm25_rank=cid,
        bm25_score=3.0,
        vector_rank=cid,
        vector_score=0.9,
        rrf_score=0.03,
    )


def test_context_budget_truncates_chunks_and_history_using_chat_tokenizer():
    chunks = [_make_chunk(i, f"Chunk {i} " + ("word " * 80)) for i in range(1, 5)]
    history = [
        Message(
            conversation_id=1,
            owner_id=1,
            role="user",
            content="Old turn " + ("x" * 200),
            mode="sources_only",
            created_at="2026-01-01T00:00:00Z",
        ),
        Message(
            conversation_id=1,
            owner_id=1,
            role="assistant",
            content="Recent reply",
            mode="sources_only",
            created_at="2026-01-01T00:00:01Z",
        ),
    ]
    fitted_chunks, fitted_hist = fit_chunks_and_history_to_budget(
        chunks=chunks,
        history=history,
        user_message="Question?",
        template_overhead_tokens=100,
        notes_tokens=0,
        budget_tokens=450,
        token_counter=estimate_tokens_fallback,
    )
    # Budget is tight: not all 4 chunks fit, and only the most recent history fits.
    assert 1 <= len(fitted_chunks) < len(chunks)
    assert len(fitted_hist) == 1
    assert fitted_hist[0].content == "Recent reply"


def _seed_chat_app(
    config_file,
    *,
    chat_tokens: list[str] | None = None,
    fail_chat: bool = False,
    seed_source: bool = True,
    configure_embeddings: bool = True,
) -> tuple[FastAPI, dict[str, Any]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    captured_requests: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/embeddings"):
            inputs = body["input"]
            data = [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(inputs))]
            return httpx.Response(200, json={"data": data})
        if request.url.path.endswith("/chat/completions"):
            captured_requests.append(body)
            if fail_chat:
                return httpx.Response(502, json={"error": {"message": "upstream down"}})
            tokens = chat_tokens if chat_tokens is not None else ["Bears ", "use traps [S1]."]
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chat_body(tokens),
            )
        return httpx.Response(404)

    app.state.provider_transport = httpx.MockTransport(_handler)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        alice = u_repo.create("alice", "alice-pass-1", role="user")
        bob = u_repo.create("bob", "bob-pass-1", role="user")

        s_alice = SettingsRepository(session, alice.id, actor=alice, secrets=app.state.secrets)
        s_alice.set("chat_base_url", "http://127.0.0.1:8080/v1")
        s_alice.set("chat_model_id", "qwen-test")
        if configure_embeddings:
            s_alice.set("embedding_base_url", "http://127.0.0.1:8081/v1")
            s_alice.set("embedding_model_id", "emb-test")
            s_alice.set("embedding_dim", 4)

        p_alice = ProjectRepository(session, alice.id).create("Bears")
        p_bob = ProjectRepository(session, bob.id).create("Bob Private")

        chunk_id: int | None = None
        src_id: int | None = None
        if seed_source:
            src = SourceRepository(session, alice.id).create(
                project_id=p_alice.id, kind="file", title="en_bear_monitoring.md"
            )
            ch = Chunk(
                source_id=src.id,
                owner_id=alice.id,
                parent_id=None,
                index_version=3,
                file_sha256="sha",
                parser_version="md-1",
                chunk_config_version=1,
                embedding_model_id="emb-test",
                embedding_dim=4,
                lang="en",
                page=1,
                char_start=0,
                char_end=60,
                token_count=20,
                heading_path="1.2",
                text="Data uses 128 camera traps and GPS collars on 23 bears.",
            )
            session.add(ch)
            session.flush()
            conn = session.connection()
            upsert_fts_rows(conn, [FtsRecord(ch.id, src.id, alice.id, 3, "1.2", ch.text)])
            store = SQLiteVecStore(app.state.engine, dim=4, ensure_table=False)
            store.upsert(
                [VectorRecord(ch.id, [1.0, 0.0, 0.0, 0.0], src.id, alice.id, 3)],
                conn=conn,
            )
            now = utc_now_iso()
            session.add(
                IndexBuild(
                    source_id=src.id,
                    index_version=3,
                    embedding_model_id="emb-test",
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
            src.active_index_version = 3
            src.status = "ready"
            chunk_id = ch.id
            src_id = src.id

        session.commit()
        ctx: dict[str, Any] = {
            "alice_id": alice.id,
            "alice_proj": p_alice.id,
            "bob_proj": p_bob.id,
            "src_id": src_id,
            "chunk_id": chunk_id,
            "captured": captured_requests,
        }
    finally:
        session.close()

    return app, ctx


def test_chat_sources_only_streams_validates_and_persists_provenance_v1(config_file):
    app, ctx = _seed_chat_app(
        config_file,
        chat_tokens=["The network uses ", "128 camera traps [S1] and [S9]."],
    )
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "How many camera traps are used?",
                "mode": "sources_only",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]

        events = _parse_sse(resp.text)
        event_names = [name for name, _ in events]
        assert event_names == ["token", "token", "citations", "done"]

        citations_ev = events[2][1]
        assert len(citations_ev["citations"]) == 2
        assert citations_ev["citations"][0]["marker"] == "S1"
        assert citations_ev["citations"][0]["status"] == "valid"
        assert citations_ev["citations"][0]["chunk_id"] == ctx["chunk_id"]
        assert citations_ev["citations"][1]["marker"] == "S9"
        assert citations_ev["citations"][1]["status"] == "invalid"

        done_ev = events[3][1]
        assert done_ev["mode"] == "sources_only"
        assert done_ev["conversation_title"] == "How many camera traps are used?"
        prov = done_ev["provenance"]
        assert prov["provenance_schema_version"] == PROVENANCE_SCHEMA_VERSION
        assert prov["chat_model"]["id"] == "qwen-test"
        assert prov["mode"] == "sources_only"
        assert prov["index_versions"] == {str(ctx["src_id"]): 3}
        assert prov["retrieved"][0]["marker"] == "S1"
        assert prov["retrieved"][0]["index_version"] == 3
        assert prov["citations"] == [
            {"marker": "S1", "chunk_id": str(ctx["chunk_id"]), "status": "valid"},
            {"marker": "S9", "chunk_id": None, "status": "invalid"},
        ]

        # Verify persisted messages in DB and via GET /api/conversations/{id}/messages.
        conv_id = done_ev["conversation_id"]
        msgs_resp = client.get(f"/api/conversations/{conv_id}/messages")
        assert msgs_resp.status_code == 200
        msgs = msgs_resp.json()
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["mode"] == "sources_only"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["mode"] == "sources_only"
        assert msgs[1]["citations"][0]["status"] == "valid"
        assert msgs[1]["citations"][1]["status"] == "invalid"
        assert msgs[1]["provenance"]["provenance_schema_version"] == 1


def test_chat_assisted_mode_works_without_sources_or_embeddings(config_file):
    app, ctx = _seed_chat_app(
        config_file,
        chat_tokens=["Brown bears are omnivores."],
        seed_source=False,
        configure_embeddings=False,
    )
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "What do brown bears eat in general?",
                "mode": "assisted",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert [name for name, _ in events] == ["token", "citations", "done"]
        assert events[1][1]["citations"] == []
        done = events[2][1]
        assert done["mode"] == "assisted"
        assert done["provenance"]["mode"] == "assisted"
        assert done["provenance"]["retrieved"] == []
        assert "assisted chat mode" in ctx["captured"][0]["messages"][0]["content"]


def test_chat_provider_error_emits_error_and_does_not_persist_assistant_message(config_file):
    app, ctx = _seed_chat_app(config_file, fail_chat=True)
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "Trigger error",
                "mode": "sources_only",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert len(events) == 1
        assert events[0][0] == "error"
        conv_id = events[0][1]["conversation_id"]

    # User message is durable; NO assistant message was persisted before validation!
    session = app.state.session_factory()
    try:
        msgs = MessageRepository(session, ctx["alice_id"]).list_by_conversation(conv_id)
        assert len(msgs) == 1
        assert msgs[0].role == "user"
        assert decode_json_field(msgs[0].provenance) is None
    finally:
        session.close()


def test_chat_and_conversations_enforce_tenant_isolation_and_csrf(config_file):
    app, ctx = _seed_chat_app(config_file)
    with TestClient(app) as client:
        # Anonymous -> 401.
        anon = client.post(
            "/api/chat", json={"project_id": ctx["alice_proj"], "message": "hi"}
        )
        assert anon.status_code == 401

        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        # Missing CSRF -> 403.
        no_csrf = client.post(
            "/api/chat", json={"project_id": ctx["bob_proj"], "message": "hi"}
        )
        assert no_csrf.status_code == 403

        # Bob cannot chat in Alice's project -> 404.
        cross = client.post(
            "/api/chat",
            json={"project_id": ctx["alice_proj"], "message": "steal", "mode": "sources_only"},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert cross.status_code == 404

        # Invalid mode -> 422.
        bad_mode = client.post(
            "/api/chat",
            json={"project_id": ctx["bob_proj"], "message": "hi", "mode": "magic"},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert bad_mode.status_code == 422


def test_chat_separates_think_tags_and_persists_reasoning(config_file):
    # Split <think> and </think> across chunk boundaries to verify incremental parser.
    app, ctx = _seed_chat_app(
        config_file,
        chat_tokens=[
            "<th",
            "ink>Check source [S99] first.</thi",
            "nk>\n\nThere are 128 camera traps [S1].",
        ],
    )
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "How many traps?",
                "mode": "sources_only",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        reasoning_text = "".join(data["delta"] for name, data in events if name == "reasoning")
        token_text = "".join(data["delta"] for name, data in events if name == "token")
        assert reasoning_text == "Check source [S99] first."
        assert token_text == "There are 128 camera traps [S1]."

        # Citation validation only runs on the final answer (so [S99] inside <think> is ignored).
        cit_ev = next(data for name, data in events if name == "citations")
        assert [c["marker"] for c in cit_ev["citations"]] == ["S1"]
        assert cit_ev["has_invalid"] is False

        done_ev = next(data for name, data in events if name == "done")
        assert done_ev["provenance"]["reasoning"] == "Check source [S99] first."

        msgs = client.get(f"/api/conversations/{done_ev['conversation_id']}/messages").json()
        assert msgs[1]["content"] == "There are 128 camera traps [S1]."
        assert msgs[1]["reasoning"] == "Check source [S99] first."


def test_chat_streams_reasoning_content_from_provider(config_file):
    app, ctx = _seed_chat_app(config_file, seed_source=False, configure_embeddings=False)

    def _reasoning_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            chunks = [
                {"model": "qwen3", "choices": [{"delta": {"reasoning_content": "Step 1. "}}]},
                {"model": "qwen3", "choices": [{"delta": {"reasoning_content": "Step 2."}}]},
                {"model": "qwen3", "choices": [{"delta": {"content": "Final reply."}}]},
                {"model": "qwen3", "choices": [{"delta": {}, "finish_reason": "stop"}]},
            ]
            lines = [f"data: {json.dumps(c)}\n\n" for c in chunks]
            lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(lines).encode("utf-8"),
            )
        return httpx.Response(404)

    app.state.provider_transport = httpx.MockTransport(_reasoning_handler)

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "Think about this",
                "mode": "assisted",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert "".join(d["delta"] for n, d in events if n == "reasoning") == "Step 1. Step 2."
        assert "".join(d["delta"] for n, d in events if n == "token") == "Final reply."
        done_ev = next(d for n, d in events if n == "done")
        msgs = client.get(f"/api/conversations/{done_ev['conversation_id']}/messages").json()
        assert msgs[1]["reasoning"] == "Step 1. Step 2."
        assert msgs[1]["content"] == "Final reply."
