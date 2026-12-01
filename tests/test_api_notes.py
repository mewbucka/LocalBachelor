"""Notes CRUD API, Save Answer, live Notes page, and Notes-as-context tests (roadmap 5.5)."""

from __future__ import annotations

import json
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def _sse_body(text: str) -> bytes:
    chunk = {"id": "c1", "model": "qwen", "choices": [{"delta": {"content": text}}]}
    finish = {"id": "c1", "model": "qwen", "choices": [{"delta": {}, "finish_reason": "stop"}]}
    return (
        f"data: {json.dumps(chunk)}\n\n"
        f"data: {json.dumps(finish)}\n\n"
        "data: [DONE]\n\n"
    ).encode()


def _seed_notes_app(config_file) -> tuple[FastAPI, dict[str, Any]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    captured_prompts: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/chat/completions"):
            captured_prompts.append(body["messages"][0]["content"])
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_sse_body("OK from notes test."),
            )
        return httpx.Response(404)

    app.state.provider_transport = httpx.MockTransport(_handler)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        alice = u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        bob = u_repo.create("bob", "bob-pass-1", role="user", lang="uk")

        s_alice = SettingsRepository(session, alice.id, actor=alice, secrets=app.state.secrets)
        s_alice.set("chat_base_url", "http://127.0.0.1:8080/v1")
        s_alice.set("chat_model_id", "qwen")

        p_alice = ProjectRepository(session, alice.id).create("Alice Research")
        p_bob = ProjectRepository(session, bob.id).create("Bob Research")
        conv = ConversationRepository(session, alice.id).create(p_alice.id, "Thread 1")
        amsg = MessageRepository(session, alice.id).create(
            conversation_id=conv.id,
            role="assistant",
            content="The park was founded in 1980 [S1].",
            mode="sources_only",
            citations=[
                {
                    "marker": "S1",
                    "chunk_id": 10,
                    "source_id": 4,
                    "source_title": "uk_bear_population.md",
                    "page": 1,
                    "heading_path": "1.3",
                    "status": "valid",
                }
            ],
        )
        session.commit()
        ctx: dict[str, Any] = {
            "alice_proj": p_alice.id,
            "bob_proj": p_bob.id,
            "alice_msg": amsg.id,
            "captured_prompts": captured_prompts,
        }
    finally:
        session.close()
    return app, ctx


def test_notes_crud_save_answer_live_page_and_isolation(config_file):
    app, ctx = _seed_notes_app(config_file)
    with TestClient(app) as client:
        # Anonymous -> 401 on API, 303 on /notes page.
        assert client.get("/api/notes").status_code == 401
        assert client.get("/notes", follow_redirects=False).status_code == 303

        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # Sidebar has live /notes link and NO "Coming soon" badge.
        home_html = client.get("/").text
        assert 'href="/notes"' in home_html
        assert "lb-nav-soon" not in home_html

        # Save assistant answer -> preserves [S1] and References!
        save_res = client.post(
            "/api/notes",
            json={"project_id": ctx["alice_proj"], "message_id": ctx["alice_msg"]},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert save_res.status_code == 201
        saved = save_res.json()
        assert saved["message_id"] == ctx["alice_msg"]
        assert "[S1]" in saved["content"]
        assert "uk_bear_population.md" in saved["content"]

        # Create manual note, update it, list it, and view live /notes page.
        man_res = client.post(
            "/api/notes",
            json={
                "project_id": ctx["alice_proj"],
                "title": "Field hypothesis",
                "content": "Check winter migration corridors.",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert man_res.status_code == 201
        note_id = man_res.json()["id"]

        patch_res = client.patch(
            f"/api/notes/{note_id}",
            json={"content": "Updated winter migration corridors."},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert patch_res.status_code == 200
        assert "Updated winter" in patch_res.json()["content"]

        notes_html = client.get("/notes").text
        assert "Field hypothesis" in notes_html
        assert "Updated winter migration corridors." in notes_html

        # Bob cannot read, update, or delete Alice's notes (tenant isolation).
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        assert client.get("/api/notes").json() == []
        assert (
            client.get(f"/api/notes?project_id={ctx['alice_proj']}").status_code == 404
        )
        assert (
            client.patch(
                f"/api/notes/{note_id}",
                json={"title": "Hacked"},
                headers={"X-CSRF-Token": _csrf(client)},
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/notes/{note_id}", headers={"X-CSRF-Token": _csrf(client)}
            ).status_code
            == 404
        )
        # Ukrainian /notes page has no "Скоро" badge.
        uk_home = client.get("/").text
        assert "lb-nav-soon" not in uk_home
        assert "Нотатки" in uk_home

        # Alice deletes her own note cleanly.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        del_res = client.delete(
            f"/api/notes/{note_id}", headers={"X-CSRF-Token": _csrf(client)}
        )
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True


def test_notes_as_context_toggle_is_request_scoped_in_chat(config_file):
    app, ctx = _seed_notes_app(config_file)
    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        client.post(
            "/api/notes",
            json={
                "project_id": ctx["alice_proj"],
                "title": "Secret Memo",
                "content": "Unique marker XYZZY-42 for prompt injection check.",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )

        # include_notes=False -> note is NOT included in system prompt.
        r1 = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "Hello",
                "mode": "assisted",
                "include_notes": False,
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert r1.status_code == 200
        assert "XYZZY-42" not in ctx["captured_prompts"][0]

        # include_notes=True -> note IS included in {{notes}} of system prompt!
        r2 = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "Hello with notes",
                "mode": "assisted",
                "include_notes": True,
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert r2.status_code == 200
        assert "XYZZY-42" in ctx["captured_prompts"][1]
        assert "Secret Memo" in ctx["captured_prompts"][1]
