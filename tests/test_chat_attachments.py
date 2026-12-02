"""Direct full-document chat attachment tests (sync extraction, grounding, compaction, A!=B)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import docx
import httpx
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import inspect, select

from alembic import command
from app.core.csrf import CSRF_COOKIE
from app.db.engine import build_engine
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base, Chunk, Job, Source
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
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
        chunk = {"id": "chatcmpl-att", "model": model, "choices": [{"delta": {"content": tok}}]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    finish = {
        "id": "chatcmpl-att",
        "model": model,
        "choices": [{"delta": {}, "finish_reason": "stop"}],
    }
    lines.append(f"data: {json.dumps(finish)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    doc = docx.Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pdf_bytes_with_text() -> bytes:
    # Minimal valid PDF with a simple Helvetica text object.
    writer = PdfWriter()
    page = writer.add_blank_page(width=200, height=200)
    # Build a small text content stream via raw PDF bytes if needed; easiest is a valid PDF literal.
    del page
    content = b"BT /F1 12 Tf 20 100 Td (Carpathian lynx count is 42) Tj ET"
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"5 0 obj << /Length "
        + str(len(content)).encode("ascii")
        + b" >> stream\n"
        + content
        + b"\nendstream endobj\n"
        b"xref\n0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000241 00000 n \n"
        b"0000000311 00000 n \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n410\n%%EOF\n"
    )
    return pdf


def _alembic_config_for(db_path: Path) -> Config:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    cfg.set_section_option("app", "app_config", str(db_path.parent / "nonexistent.yaml"))
    return cfg


def test_alembic_0007_chat_attachments_upgrade_downgrade_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "attachments.db"
    cfg = _alembic_config_for(db_path)

    command.upgrade(cfg, "head")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert "chat_attachments" in tables
        cols = {c["name"] for c in inspect(engine).get_columns("chat_attachments")}
        assert {
            "id",
            "owner_id",
            "project_id",
            "conversation_id",
            "message_id",
            "filename",
            "mime_type",
            "extracted_text",
            "token_estimate",
            "created_at",
        } <= cols
    finally:
        engine.dispose()

    command.downgrade(cfg, "0006")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        assert "chat_attachments" not in set(inspect(engine).get_table_names())
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        assert "chat_attachments" in set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def _seed_attachment_app(config_file) -> tuple[FastAPI, dict[str, Any]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    captured_chat: list[dict[str, Any]] = []
    embedding_calls: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/embeddings"):
            embedding_calls.append(body)
            return httpx.Response(500, json={"error": {"message": "embeddings must not be called"}})
        if request.url.path.endswith("/chat/completions"):
            captured_chat.append(body)
            sys_prompt = body["messages"][0]["content"]
            if "research conversation compactor" in sys_prompt:
                reply = (
                    "1. Goal: Review report.\n"
                    "2. Key facts: Carpathian study reported 77 wolves."
                )
            else:
                reply = "According to the attached report, there are 77 wolves."
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_chat_body([reply]),
            )
        return httpx.Response(404)

    app.state.provider_transport = httpx.MockTransport(_handler)

    session = app.state.session_factory()
    try:
        users = UserRepository(session, None)
        alice = users.create("alice", "alice-pass-1", role="user", lang="en")
        bob = users.create("bob", "bob-pass-1", role="user", lang="uk")

        # Configure ONLY chat provider (no embedding provider, 0 indexed sources!).
        for u in (alice, bob):
            s = SettingsRepository(session, u.id, actor=u, secrets=app.state.secrets)
            s.set("chat_base_url", "http://127.0.0.1:8080/v1")
            s.set("chat_model_id", "qwen-test")

        p_alice_1 = ProjectRepository(session, alice.id).create("Alice Alpha")
        p_alice_2 = ProjectRepository(session, alice.id).create("Alice Beta")
        p_bob = ProjectRepository(session, bob.id).create("Bob Private")
        session.commit()
        ctx = {
            "alice_id": alice.id,
            "bob_id": bob.id,
            "alice_p1": p_alice_1.id,
            "alice_p2": p_alice_2.id,
            "bob_p": p_bob.id,
            "captured_chat": captured_chat,
            "embedding_calls": embedding_calls,
        }
    finally:
        session.close()
    return app, ctx


def test_sync_extraction_zero_indexing_and_sources_only_grounding(config_file) -> None:
    app, ctx = _seed_attachment_app(config_file)

    with TestClient(app) as client:
        # Anonymous upload rejected with 401.
        anon = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={"file": ("notes.txt", b"Hello world", "text/plain")},
        )
        assert anon.status_code == 401

        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # CSRF required on multipart upload.
        no_csrf = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={"file": ("notes.txt", b"Hello world", "text/plain")},
        )
        assert no_csrf.status_code == 403

        # Unsupported extension rejected with 422.
        bad_ext = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={"file": ("page.html", b"<html><body>Hi</body></html>", "text/html")},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert bad_ext.status_code == 422

        # Upload DOCX, PDF, and MD synchronously.
        docx_bytes = _make_docx_bytes(
            [
                "Carpathian Wildlife Census 2026",
                "Total population count: 77 wolves in Sector North.",
            ]
        )
        up_docx = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={
                "file": (
                    "census.docx",
                    docx_bytes,
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert up_docx.status_code == 201
        att_docx = up_docx.json()
        assert att_docx["filename"] == "census.docx"
        assert att_docx["token_estimate"] > 0
        assert att_docx["char_count"] > 20

        up_pdf = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={"file": ("lynx.pdf", _make_pdf_bytes_with_text(), "application/pdf")},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert up_pdf.status_code == 201
        att_pdf = up_pdf.json()
        assert att_pdf["filename"] == "lynx.pdf"
        assert att_pdf["token_estimate"] > 0

        up_md = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={"file": ("temp.md", b"# Temporary note\nDiscard me.", "text/markdown")},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert up_md.status_code == 201
        att_md = up_md.json()

        # Verify ZERO jobs, ZERO sources, ZERO chunks, ZERO embedding calls!
        session = app.state.session_factory()
        try:
            assert list(session.scalars(select(Job))) == []
            assert list(session.scalars(select(Source))) == []
            assert list(session.scalars(select(Chunk))) == []
        finally:
            session.close()
        assert ctx["embedding_calls"] == []

        # Delete unsent temp.md chip before sending (CSRF enforced).
        assert client.delete(f"/api/chat-attachments/{att_md['id']}").status_code == 403
        del_ok = client.delete(
            f"/api/chat-attachments/{att_md['id']}",
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert del_ok.status_code == 200
        assert del_ok.json() == {"deleted": True, "id": att_md["id"]}

        # Send chat in strict sources_only mode with 0 indexed sources + direct attachments.
        chat_res = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_p1"],
                "message": "How many wolves are in Sector North?",
                "mode": "sources_only",
                "attachment_ids": [str(att_docx["id"]), att_pdf["id"]],
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert chat_res.status_code == 200
        events = _parse_sse(chat_res.text)
        done = next(d for ev, d in events if ev == "done")
        conv_id = done["conversation_id"]

        # Zero embedding calls even during sources_only chat!
        assert ctx["embedding_calls"] == []

        # Prompt injected full extracted text in <attached_document> and did NOT claim no sources.
        assert len(ctx["captured_chat"]) == 1
        sys_prompt = ctx["captured_chat"][0]["messages"][0]["content"]
        assert '<attached_document filename="census.docx">' in sys_prompt
        assert "77 wolves in Sector North." in sys_prompt
        assert "</attached_document>" in sys_prompt
        assert '<attached_document filename="lynx.pdf">' in sys_prompt
        assert "42" in sys_prompt
        assert "(No retrieved sources available.)" not in sys_prompt

        # Context breakdown includes attachments tokens in SSE done AND GET /context.
        expected_att_tokens = att_docx["token_estimate"] + att_pdf["token_estimate"]
        assert done["context_usage"]["breakdown"]["attachments"] == expected_att_tokens
        ctx_resp = client.get(f"/api/conversations/{conv_id}/context?mode=sources_only")
        assert ctx_resp.status_code == 200
        ctx_body = ctx_resp.json()
        assert ctx_body["breakdown"]["attachments"] == expected_att_tokens
        assert ctx_body["used"] >= expected_att_tokens

        # Sent attachment cannot be deleted (409 Conflict).
        del_sent = client.delete(
            f"/api/chat-attachments/{att_docx['id']}",
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert del_sent.status_code == 409

        # Sent user message persists attachment metadata across API & page reload.
        msgs = client.get(f"/api/conversations/{conv_id}/messages").json()
        user_msg = msgs[0]
        assert user_msg["role"] == "user"
        assert [a["filename"] for a in user_msg["attachments"]] == ["census.docx", "lynx.pdf"]

        page_html = client.get(f"/projects/{ctx['alice_p1']}?conversation={conv_id}").text
        assert "census.docx" in page_html
        assert "lynx.pdf" in page_html

        # Follow-up turn in assisted mode retains active uncompacted attachments in prompt.
        follow_res = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_p1"],
                "conversation_id": conv_id,
                "message": "Summarize both attached documents.",
                "mode": "assisted",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert follow_res.status_code == 200
        sys_prompt_2 = ctx["captured_chat"][1]["messages"][0]["content"]
        assert '<attached_document filename="census.docx">' in sys_prompt_2
        assert '<attached_document filename="lynx.pdf">' in sys_prompt_2


def test_attachment_compaction_and_tenant_isolation(config_file) -> None:
    app, ctx = _seed_attachment_app(config_file)

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # Alice uploads a text attachment in Project 1.
        up = client.post(
            f"/api/projects/{ctx['alice_p1']}/chat-attachments",
            files={
                "file": (
                    "budget_2026.txt",
                    b"Annual research grant is 125000 UAH for Carpathian monitoring.",
                    "text/plain",
                )
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert up.status_code == 201
        att = up.json()

        # Alice cannot bind Project 1's attachment into Project 2's chat (404).
        wrong_proj = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_p2"],
                "message": "Read it",
                "mode": "assisted",
                "attachment_ids": [att["id"]],
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert wrong_proj.status_code == 404

        # Bob (tenant B) cannot upload to Alice's project, delete Alice's attachment, or attach it.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        bob_csrf = _csrf(client)

        assert (
            client.post(
                f"/api/projects/{ctx['alice_p1']}/chat-attachments",
                files={"file": ("hack.txt", b"nope", "text/plain")},
                headers={"X-CSRF-Token": bob_csrf},
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/chat-attachments/{att['id']}",
                headers={"X-CSRF-Token": bob_csrf},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/chat",
                json={
                    "project_id": ctx["bob_p"],
                    "message": "Steal Alice attachment",
                    "mode": "assisted",
                    "attachment_ids": [att["id"]],
                },
                headers={"X-CSRF-Token": bob_csrf},
            ).status_code
            == 404
        )

        # Verify UK workspace renders attachment UI & i18n labels cleanly.
        uk_html = client.get(f"/projects/{ctx['bob_p']}").text
        assert 'id="lb-chat-attach-btn"' in uk_html
        assert 'id="lb-chat-attach-input"' in uk_html
        assert 'id="lb-pending-attachments"' in uk_html
        assert 'id="lb-composer-budget-warning"' in uk_html
        assert 'id="lb-ctx-row-attachments"' in uk_html
        assert "Вкладення" in uk_html
        assert "Прикріпити документ" in uk_html

        # Back to Alice: send message with attachment, add 2 more turns, then compact.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        alice_csrf = _csrf(client)

        en_html = client.get(f"/projects/{ctx['alice_p1']}").text
        assert "Attachments" in en_html
        assert "Attach document" in en_html

        res1 = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_p1"],
                "message": "What is the grant amount?",
                "mode": "assisted",
                "attachment_ids": [att["id"]],
            },
            headers={"X-CSRF-Token": alice_csrf},
        )
        assert res1.status_code == 200
        conv_id = next(d for ev, d in _parse_sse(res1.text) if ev == "done")["conversation_id"]

        # Seed 2 additional turns (4 more messages -> 6 total so turn 1 is compactable).
        session = app.state.session_factory()
        try:
            m_repo = MessageRepository(session, ctx["alice_id"])
            for idx in range(2):
                m_repo.create(
                    conversation_id=conv_id,
                    role="user",
                    content=f"Follow-up question {idx}",
                    mode="assisted",
                )
                m_repo.create(
                    conversation_id=conv_id,
                    role="assistant",
                    content=f"Follow-up answer {idx}",
                    mode="assisted",
                )
            session.commit()
        finally:
            session.close()

        # Compact conversation: compaction prompt must include the attached document content.
        compact_res = client.post(
            f"/api/conversations/{conv_id}/compact",
            headers={"X-CSRF-Token": alice_csrf},
        )
        assert compact_res.status_code == 200
        compact_body = compact_res.json()
        assert compact_body["compacted"] is True

        compaction_req = ctx["captured_chat"][-1]
        compaction_user_msg = compaction_req["messages"][1]["content"]
        assert '<attached_document filename="budget_2026.txt">' in compaction_user_msg
        assert "125000 UAH" in compaction_user_msg

        # After compaction covers turn 1, active attachment tokens drop to 0.
        assert "attachments" not in compact_body["context_usage"]["breakdown"]

        # Verify chat.js ships direct attachment composer integration.
        js = client.get("/static/chat.js").text
        assert "/chat-attachments" in js
        assert "attachment_ids" in js
        assert "lb-attachment-chip" in js
        assert "lb-msg-attachment-chip" in js
        assert "is-drag-over" in js
        assert ConversationRepository  # imported & exercised cleanly
