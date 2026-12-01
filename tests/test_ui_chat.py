"""Chat UI rendering, Ink theme token compliance, and i18n tests (roadmap 5.4)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def test_project_chat_ui_renders_modes_conversations_and_static_js(config_file):
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        alice = u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        petr = u_repo.create("petr", "petr-pass-1", role="user", lang="uk")

        p_alice = ProjectRepository(session, alice.id).create("Research EN")
        conv = ConversationRepository(session, alice.id).create(p_alice.id, "Bear cameras")
        MessageRepository(session, alice.id).create(
            conversation_id=conv.id,
            role="user",
            content="How many camera traps?",
            mode="sources_only",
        )
        MessageRepository(session, alice.id).create(
            conversation_id=conv.id,
            role="assistant",
            content="There are 128 camera traps [S1] and [S9].",
            mode="sources_only",
            citations=[
                {
                    "marker": "S1",
                    "chunk_id": 11,
                    "source_id": 2,
                    "source_title": "en_bear_monitoring.md",
                    "page": 1,
                    "heading_path": "1.2",
                    "status": "valid",
                },
                {
                    "marker": "S9",
                    "chunk_id": None,
                    "source_id": None,
                    "source_title": None,
                    "page": None,
                    "heading_path": None,
                    "status": "invalid",
                    "reason": "unknown_marker",
                },
            ],
        )

        p_petr = ProjectRepository(session, petr.id).create("Дослідження UK")
        session.commit()
        alice_pid, petr_pid = p_alice.id, p_petr.id
    finally:
        session.close()

    with TestClient(app) as client:
        # Static chat.js & favicon.svg are served (no Node build).
        js_res = client.get("/static/chat.js")
        assert js_res.status_code == 200
        assert "lb-cite-valid" in js_res.text
        assert "lb-cite-invalid" in js_res.text
        assert "lbOpenChunkViewer" in js_res.text
        assert "lb-reasoning-block" in js_res.text
        assert "lb-thinking-indicator" in js_res.text

        fav_res = client.get("/static/favicon.svg")
        assert fav_res.status_code == 200
        assert "svg" in fav_res.headers["content-type"]
        assert "<svg" in fav_res.text

        # English workspace view.
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_en = client.get(f"/projects/{alice_pid}").text
        assert 'href="/static/favicon.svg"' in html_en
        assert 'src="/static/favicon.svg"' in html_en
        assert 'id="lb-chat-workspace"' in html_en
        assert 'id="lb-tab-sources"' in html_en
        assert 'id="lb-tab-viewer"' in html_en
        assert 'id="lb-confirm-dialog"' in html_en
        assert "lb-project-delete-icon" in html_en
        assert "Sources only" in html_en
        assert "Chat + sources" in html_en
        assert "Bear cameras" in html_en
        assert 'src="/static/chat.js"' in html_en
        assert "128 camera traps [S1] and [S9]." in html_en

        # Ukrainian workspace view.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass-1"})
        html_uk = client.get(f"/projects/{petr_pid}").text
        assert "Тільки джерела" in html_uk
        assert "Чат + джерела" in html_uk
        assert "Новий чат" in html_uk
        assert "Перегляд" in html_uk
        assert "← Джерела" in html_uk
        assert "Роздуми" in html_uk
