"""Tests for Commit 2: detached background chat streaming, reconnect/stop, and source chips."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, IndexBuild
from app.models.base import utc_now_iso
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.citations import MarkerTarget, summarize_used_sources, validate_citations
from tests.conftest import stamp_alembic_head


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


class _GatedAsyncByteStream(httpx.AsyncByteStream):
    """Streaming SSE response body gated by asyncio events for deterministic tests."""

    def __init__(
        self,
        *,
        initial_chunks: list[bytes],
        after_gate_chunks: list[bytes],
        first_sent: asyncio.Event,
        gate: asyncio.Event,
        closed_flag: list[bool],
    ) -> None:
        self._initial = initial_chunks
        self._after = after_gate_chunks
        self._first_sent = first_sent
        self._gate = gate
        self._closed_flag = closed_flag

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._initial:
            yield chunk
        self._first_sent.set()
        await self._gate.wait()
        for chunk in self._after:
            yield chunk

    async def aclose(self) -> None:
        self._closed_flag.append(True)


def _sse_chunk(delta: dict[str, Any], *, finish_reason: str | None = None) -> bytes:
    choice: dict[str, Any] = {"delta": delta}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    payload = {"id": "cmpl-1", "model": "qwen-bg", "choices": [choice]}
    return f"data: {json.dumps(payload)}\n\n".encode()


def _seed_app(config_file) -> tuple[FastAPI, dict[str, Any]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    sess = app.state.session_factory()
    try:
        u_repo = UserRepository(sess, None)
        alice = u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        bob = u_repo.create("bob", "bob-pass-1", role="user", lang="uk")

        for u in (alice, bob):
            s_repo = SettingsRepository(sess, u.id, actor=u, secrets=app.state.secrets)
            s_repo.set("chat_base_url", "http://127.0.0.1:8080/v1")
            s_repo.set("chat_model_id", "qwen-bg")
            s_repo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
            s_repo.set("embedding_model_id", "emb-bg")
            s_repo.set("embedding_dim", 4)

        p_alice = ProjectRepository(sess, alice.id).create("Alice Research")
        p_bob = ProjectRepository(sess, bob.id).create("Bob Research")
        conv_a = ConversationRepository(sess, alice.id).create(p_alice.id, "Conv A")
        conv_b = ConversationRepository(sess, alice.id).create(p_alice.id, "Conv B")

        # Seed a source with 3 chunks from the SAME document + 1 chunk from another document.
        src1 = SourceRepository(sess, alice.id).create(
            project_id=p_alice.id, kind="file", title="bears_report.pdf"
        )
        src2 = SourceRepository(sess, alice.id).create(
            project_id=p_alice.id, kind="file", title="wolves_notes.md"
        )
        now = utc_now_iso()
        conn = sess.connection()
        store = SQLiteVecStore(app.state.engine, dim=4, ensure_table=False)

        cids: list[int] = []
        for idx, (src_obj, text_val) in enumerate(
            [
                (src1, "Carpathian bears use 128 camera traps in sector north."),
                (src1, "Carpathian bears forage for berries and nuts in autumn."),
                (src1, "Carpathian bears hibernate in mountain dens during winter."),
                (src2, "Carpathian wolves share overlapping mountain corridors with bears."),
            ],
            start=1,
        ):
            ch = Chunk(
                source_id=src_obj.id,
                owner_id=alice.id,
                parent_id=None,
                index_version=1,
                file_sha256="sha",
                parser_version="md-1",
                chunk_config_version=1,
                embedding_model_id="emb-bg",
                embedding_dim=4,
                lang="en",
                page=idx,
                char_start=0,
                char_end=len(text_val),
                token_count=15,
                heading_path=str(idx),
                text=text_val,
            )
            sess.add(ch)
            sess.flush()
            cids.append(ch.id)
            upsert_fts_rows(
                conn, [FtsRecord(ch.id, src_obj.id, alice.id, 1, str(idx), ch.text)]
            )
            store.upsert(
                [VectorRecord(ch.id, [1.0, 0.0, 0.0, 0.0], src_obj.id, alice.id, 1)],
                conn=conn,
            )

        for src_obj in (src1, src2):
            sess.add(
                IndexBuild(
                    source_id=src_obj.id,
                    index_version=1,
                    embedding_model_id="emb-bg",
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
            src_obj.active_index_version = 1
            src_obj.status = "ready"

        sess.commit()
        ctx = {
            "alice_id": alice.id,
            "bob_id": bob.id,
            "alice_proj": p_alice.id,
            "bob_proj": p_bob.id,
            "conv_a": conv_a.id,
            "conv_b": conv_b.id,
            "src1_id": src1.id,
            "src2_id": src2.id,
            "chunk_ids": cids,
        }
    finally:
        sess.close()

    return app, ctx


def test_used_source_chips_group_all_unique_markers_per_document(config_file) -> None:
    """Multiple chunks from the same document appear as [S1, S2, S3] filename.pdf."""
    mmap = {
        "S1": MarkerTarget("S1", "S", 101, 10, "report.pdf", 1, 1, "1", 0.9, 1),
        "S2": MarkerTarget("S2", "S", 102, 10, "report.pdf", 1, 2, "2", 0.8, 2),
        "S3": MarkerTarget("S3", "S", 103, 10, "report.pdf", 1, 3, "3", 0.7, 3),
        "S4": MarkerTarget("S4", "S", 201, 20, "appendix.md", 1, 1, "1", 0.6, 4),
    }
    validated = validate_citations(
        "Summary [S1], details [S2, S3], repeat [S1], extra [S4].",
        mmap,
        mode="sources_only",
    )
    used = summarize_used_sources(validated)
    assert len(used) == 2
    assert used[0]["source_id"] == 10
    assert used[0]["source_title"] == "report.pdf"
    assert used[0]["marker"] == "S1"
    assert used[0]["markers"] == ["S1", "S2", "S3"]
    assert used[1]["source_id"] == 20
    assert used[1]["markers"] == ["S4"]

    # End-to-end persistence & GET /api/conversations/{id}/messages returns grouped markers too.
    app, ctx = _seed_app(config_file)

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/embeddings"):
            data = [
                {"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]}
                for i in range(len(body["input"]))
            ]
            return httpx.Response(200, json={"data": data})
        chunks = [
            _sse_chunk({"content": "Facts [S1], [S2], [S3] and [S4]."}),
            _sse_chunk({}, finish_reason="stop"),
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=b"".join(chunks)
        )

    app.state.provider_transport = httpx.MockTransport(_handler)

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        csrf = client.cookies[CSRF_COOKIE]
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "conversation_id": ctx["conv_a"],
                "message": "Tell me about Carpathian bears",
                "mode": "sources_only",
            },
            headers={"X-CSRF-Token": csrf},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        cit_ev = next(d for name, d in events if name == "citations")
        report_chip = next(
            s for s in cit_ev["sources"] if s["source_title"] == "bears_report.pdf"
        )
        assert len(report_chip["markers"]) == 3

        msgs = client.get(f"/api/conversations/{ctx['conv_a']}/messages").json()
        persisted_chip = next(
            s for s in msgs[-1]["sources"] if s["source_title"] == "bears_report.pdf"
        )
        assert persisted_chip["markers"] == report_chip["markers"]


def test_detached_disconnect_reconnect_409_parallel_and_tenant_isolation(config_file) -> None:
    """Verify full detached streaming lifecycle, reconnect replay, 409, parallel runs, A!=B."""
    app, ctx = _seed_app(config_file)

    async def _scenario() -> None:
        gate_a = asyncio.Event()
        first_sent_a = asyncio.Event()
        closed_a: list[bool] = []
        call_count = 0

        async def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            body = json.loads(request.content.decode("utf-8"))
            if request.url.path.endswith("/embeddings"):
                data = [
                    {"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for i in range(len(body["input"]))
                ]
                return httpx.Response(200, json={"data": data})
            call_count += 1
            if call_count == 1:
                stream = _GatedAsyncByteStream(
                    initial_chunks=[
                        _sse_chunk({"reasoning_content": "Step 1 thinking. "}),
                        _sse_chunk({"content": "Part one "}),
                    ],
                    after_gate_chunks=[
                        _sse_chunk({"content": "and part two [S1]."}),
                        _sse_chunk({}, finish_reason="stop"),
                        b"data: [DONE]\n\n",
                    ],
                    first_sent=first_sent_a,
                    gate=gate_a,
                    closed_flag=closed_a,
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, stream=stream
                )
            # Second concurrent conversation completes immediately.
            fast = b"".join(
                [
                    _sse_chunk({"content": "Parallel reply."}),
                    _sse_chunk({}, finish_reason="stop"),
                    b"data: [DONE]\n\n",
                ]
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=fast
            )

        app.state.provider_transport = httpx.MockTransport(_handler)

        # Also add a queued source in Alice's project to verify project_ids in /api/runs/active.
        s = app.state.session_factory()
        try:
            SourceRepository(s, ctx["alice_id"]).create(
                project_id=ctx["alice_proj"],
                kind="file",
                title="queued.txt",
                status="queued",
            )
            s.commit()
        finally:
            s.close()

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with (
                httpx.AsyncClient(transport=transport, base_url="http://testserver") as alice_c,
                httpx.AsyncClient(transport=transport, base_url="http://testserver") as bob_c,
                httpx.AsyncClient(transport=transport, base_url="http://testserver") as anon_c,
            ):
                # Anonymous -> 401 on all new endpoints.
                assert (await anon_c.get("/api/runs/active")).status_code == 401
                assert (
                    await anon_c.get(f"/api/conversations/{ctx['conv_a']}/stream")
                ).status_code == 401
                assert (
                    await anon_c.post(f"/api/conversations/{ctx['conv_a']}/stop")
                ).status_code == 401

                await alice_c.post(
                    "/api/auth/login", json={"username": "alice", "password": "alice-pass-1"}
                )
                alice_csrf = alice_c.cookies[CSRF_COOKIE]
                await bob_c.post(
                    "/api/auth/login", json={"username": "bob", "password": "bob-pass-1"}
                )
                bob_csrf = bob_c.cookies[CSRF_COOKIE]

                # 1. Start Conv A stream and disconnect the initial client after first tokens!
                post_task = asyncio.create_task(
                    alice_c.post(
                        "/api/chat",
                        json={
                            "project_id": ctx["alice_proj"],
                            "conversation_id": ctx["conv_a"],
                            "message": "How do Carpathian bears live?",
                            "mode": "sources_only",
                        },
                        headers={"X-CSRF-Token": alice_csrf},
                    )
                )
                await asyncio.wait_for(first_sent_a.wait(), timeout=3.0)
                # Wait briefly so background task buffers initial reasoning & token.
                await asyncio.sleep(0.05)
                # Simulate abrupt HTTP client disconnect (closing tab / cancelling fetch).
                post_task.cancel()
                try:
                    await post_task
                except asyncio.CancelledError:
                    pass

                # 2. Active runs reports Conv A + Alice's indexing project; Bob sees NOTHING!
                alice_active = (await alice_c.get("/api/runs/active")).json()
                assert alice_active["conversation_ids"] == [ctx["conv_a"]]
                assert alice_active["project_ids"] == [ctx["alice_proj"]]

                bob_active = (await bob_c.get("/api/runs/active")).json()
                assert bob_active == {"conversation_ids": [], "project_ids": []}

                # A!=B isolation: Bob gets 404 on Alice's /stream and /stop.
                assert (
                    await bob_c.get(f"/api/conversations/{ctx['conv_a']}/stream")
                ).status_code == 404
                assert (
                    await bob_c.post(
                        f"/api/conversations/{ctx['conv_a']}/stop",
                        headers={"X-CSRF-Token": bob_csrf},
                    )
                ).status_code == 404
                # Alice's run is still active after Bob's blocked stop attempt!
                assert app.state.run_manager.has_active(ctx["alice_id"], ctx["conv_a"])

                # Missing CSRF on Alice's /stop -> 403.
                assert (
                    await alice_c.post(f"/api/conversations/{ctx['conv_a']}/stop")
                ).status_code == 403

                # 3. Duplicate send to Conv A -> 409 Conflict!
                dup = await alice_c.post(
                    "/api/chat",
                    json={
                        "project_id": ctx["alice_proj"],
                        "conversation_id": ctx["conv_a"],
                        "message": "Duplicate message",
                        "mode": "sources_only",
                    },
                    headers={"X-CSRF-Token": alice_csrf},
                )
                assert dup.status_code == 409

                # 4. Parallel run in Conv B succeeds while Conv A is still running!
                resp_b = await alice_c.post(
                    "/api/chat",
                    json={
                        "project_id": ctx["alice_proj"],
                        "conversation_id": ctx["conv_b"],
                        "message": "Parallel question",
                        "mode": "assisted",
                    },
                    headers={"X-CSRF-Token": alice_csrf},
                )
                assert resp_b.status_code == 200
                ev_b = _parse_sse(resp_b.text)
                assert "".join(d["delta"] for n, d in ev_b if n == "token") == "Parallel reply."

                # 5. Reconnect to Conv A via GET /stream -> replays buffered + tails live!
                async def _release_soon() -> None:
                    await asyncio.sleep(0.05)
                    gate_a.set()

                release_task = asyncio.create_task(_release_soon())
                reconnected = await alice_c.get(f"/api/conversations/{ctx['conv_a']}/stream")
                await release_task
                assert reconnected.status_code == 200
                ev_a = _parse_sse(reconnected.text)
                assert "".join(d["delta"] for n, d in ev_a if n == "reasoning") == (
                    "Step 1 thinking. "
                )
                assert "".join(d["delta"] for n, d in ev_a if n == "token") == (
                    "Part one and part two [S1]."
                )
                assert any(n == "citations" for n, _ in ev_a)
                assert any(n == "done" for n, _ in ev_a)

                # 6. Verify final assistant message persisted to SQLite.
                msgs_a = (await alice_c.get(f"/api/conversations/{ctx['conv_a']}/messages")).json()
                assert len(msgs_a) == 2
                assert msgs_a[1]["role"] == "assistant"
                assert msgs_a[1]["content"] == "Part one and part two [S1]."
                assert msgs_a[1]["reasoning"] == "Step 1 thinking."
                assert msgs_a[1]["telemetry"] is not None

                # 7. Calling /stream after completion returns clean idle done signal.
                idle_resp = await alice_c.get(f"/api/conversations/{ctx['conv_a']}/stream")
                assert idle_resp.status_code == 200
                idle_ev = _parse_sse(idle_resp.text)
                assert len(idle_ev) == 1
                assert idle_ev[0][0] == "done"
                assert idle_ev[0][1]["idle"] is True
                assert idle_ev[0][1]["already_completed"] is True

    asyncio.run(_scenario())


def test_stop_cancels_upstream_stream_and_persists_partial_output(config_file) -> None:
    """POST /stop cancels the asyncio.Task, closes upstream HTTP stream, and saves partial text."""
    app, ctx = _seed_app(config_file)

    async def _scenario() -> None:
        gate = asyncio.Event()
        first_sent = asyncio.Event()
        closed_flag: list[bool] = []

        async def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if request.url.path.endswith("/embeddings"):
                data = [
                    {"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]}
                    for i in range(len(body["input"]))
                ]
                return httpx.Response(200, json={"data": data})
            stream = _GatedAsyncByteStream(
                initial_chunks=[
                    _sse_chunk({"content": "Partial answer [S1] before stop."}),
                ],
                after_gate_chunks=[
                    _sse_chunk({"content": " NEVER REACHED."}),
                    _sse_chunk({}, finish_reason="stop"),
                    b"data: [DONE]\n\n",
                ],
                first_sent=first_sent,
                gate=gate,
                closed_flag=closed_flag,
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=stream
            )

        app.state.provider_transport = httpx.MockTransport(_handler)

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                await client.post(
                    "/api/auth/login", json={"username": "alice", "password": "alice-pass-1"}
                )
                csrf = client.cookies[CSRF_COOKIE]

                # Start run and disconnect client once first chunk arrives.
                post_task = asyncio.create_task(
                    client.post(
                        "/api/chat",
                        json={
                            "project_id": ctx["alice_proj"],
                            "conversation_id": ctx["conv_a"],
                            "message": "Stream partial bears",
                            "mode": "sources_only",
                        },
                        headers={"X-CSRF-Token": csrf},
                    )
                )
                await asyncio.wait_for(first_sent.wait(), timeout=3.0)
                await asyncio.sleep(0.05)
                post_task.cancel()
                try:
                    await post_task
                except asyncio.CancelledError:
                    pass

                # Stop the active run.
                stop_res = await client.post(
                    f"/api/conversations/{ctx['conv_a']}/stop",
                    headers={"X-CSRF-Token": csrf},
                )
                assert stop_res.status_code == 200
                stop_body = stop_res.json()
                assert stop_body["stopped"] is True
                assert stop_body["message_id"] is not None
                # Upstream HTTP stream was closed!
                assert closed_flag

                # Partial output was validated & persisted with stopped=True in provenance.
                s = app.state.session_factory()
                try:
                    msgs = MessageRepository(s, ctx["alice_id"]).list_by_conversation(ctx["conv_a"])
                    assert len(msgs) == 2
                    assert msgs[1].content == "Partial answer [S1] before stop."
                    prov = decode_json_field(msgs[1].provenance)
                    assert prov is not None and prov.get("stopped") is True
                finally:
                    s.close()

                # Calling stop again when idle is a clean no-op.
                stop_again = await client.post(
                    f"/api/conversations/{ctx['conv_a']}/stop",
                    headers={"X-CSRF-Token": csrf},
                )
                assert stop_again.status_code == 200
                assert stop_again.json()["stopped"] is False

    asyncio.run(_scenario())


def test_ui_renders_stop_button_and_background_activity_hooks_en_uk(config_file) -> None:
    app, ctx = _seed_app(config_file)
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_en = client.get(f"/projects/{ctx['alice_proj']}").text
        assert 'id="lb-chat-stop"' in html_en
        assert "Stop" in html_en
        assert "lb-chat-activity-dot" in html_en
        assert "/api/runs/active" in html_en

        js = client.get("/static/chat.js").text
        assert "/stream" in js
        assert "/stop" in js
        assert 'markersList.join(", ")' in js

        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        html_uk = client.get(f"/projects/{ctx['bob_proj']}").text
        assert 'id="lb-chat-stop"' in html_uk
        assert "Стоп" in html_uk
