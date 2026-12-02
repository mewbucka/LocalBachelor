"""Chat UI rendering, Ink theme token compliance, and i18n tests (roadmap 5.4)."""

from __future__ import annotations

import json
import re
from pathlib import Path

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
        # Static chat.js & light/dark SVG favicons are served (no Node build).
        js_res = client.get("/static/chat.js")
        assert js_res.status_code == 200
        assert "lb-cite-valid" in js_res.text
        assert "lb-cite-invalid" in js_res.text
        assert "lbOpenChunkViewer" in js_res.text
        assert "lb-reasoning-block" in js_res.text
        assert "lb-thinking-indicator" in js_res.text
        assert "upsertSidebarConversation" in js_res.text
        assert "lb-sidebar-chat-list" in js_res.text
        assert "lbSetStreaming" in js_res.text

        for fav_path, expected_color in (
            ("/static/favicon-light.svg", "#fbfaf5"),
            ("/static/favicon-dark.svg", "#282722"),
        ):
            fav_res = client.get(fav_path)
            assert fav_res.status_code == 200
            assert "svg" in fav_res.headers["content-type"]
            assert "<svg" in fav_res.text
            assert expected_color in fav_res.text

        # English workspace view.
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_en = client.get(f"/projects/{alice_pid}").text
        assert 'href="/static/favicon-light.svg"' in html_en
        assert 'href="/static/favicon-dark.svg"' in html_en
        assert 'media="(prefers-color-scheme: light)"' in html_en
        assert 'media="(prefers-color-scheme: dark)"' in html_en
        assert 'id="lb-favicon"' in html_en
        assert 'id="lb-brand-mark"' in html_en
        assert 'src="/static/favicon-light.svg"' in html_en
        assert 'id="lb-chat-workspace"' in html_en
        # Sidebar project chat tree & new-project novalidate form.
        assert 'id="lb-project-create-form"' in html_en
        assert "novalidate" in html_en
        assert 'id="lb-sidebar-chats"' in html_en
        assert 'id="lb-sidebar-new-chat"' in html_en
        assert 'id="lb-sidebar-chat-list"' in html_en
        assert "lb-sidebar-chat-item is-active" in html_en
        assert "lb-sidebar-chat-delete" in html_en
        # Dedicated right-pane Sources + centered modal document viewer (no cramped Viewer tab).
        assert 'id="lb-context-sources-shell"' in html_en
        assert 'id="lb-tab-viewer"' not in html_en
        assert '<dialog class="lb-dialog lb-viewer-dialog"' in html_en
        assert 'id="lb-source-viewer"' in html_en
        assert 'id="lb-viewer-close"' in html_en
        assert 'id="lb-confirm-dialog"' in html_en
        assert "lb-project-delete-icon" in html_en
        assert "Sources only" in html_en
        assert "Chat + sources" in html_en
        assert "Bear cameras" in html_en
        assert re.search(r'href="/static/style\.css\?v=\d+"', html_en)
        assert re.search(r'src="/static/chat\.js\?v=\d+"', html_en)
        assert 'id="lb-scroll-to-bottom"' in html_en
        assert 'aria-label="Scroll to bottom"' in html_en
        assert "128 camera traps [S1] and [S9]." in html_en
        assert "Wait for the response to finish" in html_en
        assert "Enter a project name" in html_en

        # Ukrainian workspace view.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass-1"})
        html_uk = client.get(f"/projects/{petr_pid}").text
        assert "Тільки джерела" in html_uk
        assert "Чат + джерела" in html_uk
        assert "Новий чат" in html_uk
        assert "Перегляд документа" in html_uk
        assert "Роздуми" in html_uk
        assert "Зачекайте завершення відповіді" in html_uk
        assert "Введіть назву проєкту" in html_uk
        assert 'aria-label="Прокрутити вниз"' in html_uk


def test_sidebar_chat_tree_nests_only_under_active_project_and_respects_selection(config_file):
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).create(
            "alice", "alice-pass-1", role="user", lang="en"
        )
        p1 = ProjectRepository(session, alice.id).create("Alpha Project")
        p2 = ProjectRepository(session, alice.id).create("Beta Project")
        c1 = ConversationRepository(session, alice.id).create(p1.id, "First chat")
        c2 = ConversationRepository(session, alice.id).create(p1.id, "Second chat")
        ConversationRepository(session, alice.id).create(p2.id, "Other project chat")
        session.commit()
        p1_id, p2_id, c1_id, c2_id = p1.id, p2.id, c1.id, c2.id
    finally:
        session.close()

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_p1 = client.get(f"/projects/{p1_id}?conversation={c1_id}").text
        assert f'id="lb-sidebar-chats" data-project-id="{p1_id}"' in html_p1
        assert "First chat" in html_p1
        assert "Second chat" in html_p1
        assert "Other project chat" not in html_p1
        assert f'class="lb-sidebar-chat-item is-active" data-conversation-id="{c1_id}"' in html_p1
        assert f'class="lb-sidebar-chat-item" data-conversation-id="{c2_id}"' in html_p1

        # Switching to Beta Project nests Beta's chat tree instead.
        html_p2 = client.get(f"/projects/{p2_id}").text
        assert f'id="lb-sidebar-chats" data-project-id="{p2_id}"' in html_p2
        assert "Other project chat" in html_p2
        assert "First chat" not in html_p2


def test_streaming_perf_smart_scroll_mode_persistence_live_context_and_cache_busting(config_file):
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).create(
            "alice", "alice-pass-1", role="user", lang="en"
        )
        empty_proj = ProjectRepository(session, alice.id).create("Fresh Empty Project")
        session.commit()
        empty_pid = empty_proj.id
    finally:
        session.close()

    static_dir = Path(__file__).resolve().parent.parent / "app" / "static"
    css_mtime = int((static_dir / "style.css").stat().st_mtime)
    js_mtime = int((static_dir / "chat.js").stat().st_mtime)

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html = client.get(f"/projects/{empty_pid}").text

        # Asset cache-busting query params match file mtimes and still serve 200.
        assert f'href="/static/style.css?v={css_mtime}"' in html
        assert f'src="/static/chat.js?v={js_mtime}"' in html
        assert client.get(f"/static/style.css?v={css_mtime}").status_code == 200
        assert client.get(f"/static/chat.js?v={js_mtime}").status_code == 200

        # Brand-new 0-message conversation ships non-zero estimated system prompt + budget.
        ctx_match = re.search(
            r'<script type="application/json" id="lb-chat-initial-context">(.*?)</script>',
            html,
            flags=re.DOTALL,
        )
        assert ctx_match is not None
        init_ctx = json.loads(ctx_match.group(1))
        assert init_ctx["budget"] == 65536
        assert init_ctx["breakdown"]["system"] > 0
        assert init_ctx["used"] == init_ctx["breakdown"]["system"]
        assert init_ctx["free"] > 0

        # Active mode toggle renders both is-active and aria-pressed.
        assert 'lb-mode-btn is-active"' in html

        # Unified Ink composer structure: pending attachments at top, borderless
        # auto-growing textarea, and single aligned bottom toolbar.
        assert 'class="lb-chat-composer lb-composer"' in html
        assert 'class="lb-composer-input-wrap"' in html
        assert 'class="lb-composer-toolbar"' in html
        assert 'class="lb-composer-toolbar-left"' in html
        assert 'class="lb-composer-toolbar-right"' in html
        assert 'rows="1"' in html
        assert html.index('id="lb-pending-attachments"') < html.index('id="lb-chat-input"')
        assert html.index('id="lb-chat-input"') < html.index('class="lb-composer-toolbar"')

        # Inspect chat.js contracts: O(1) appendData for reasoning, adaptive rAF
        # smooth-reveal streaming (replacing 120ms full-card re-renders), frozen
        # committed Markdown blocks, numeric source chip sort, auto-resizing composer,
        # smart auto-scroll (56px, rAF), persistent lb_chat_mode, and live token estimator.
        js = client.get("/static/chat.js").text
        assert "appendData(" in js
        assert "MARKDOWN_RENDER_INTERVAL_MS" not in js
        assert "findCommittedMarkdownEnd" in js
        assert "computeAdaptiveDrainChars" in js
        assert "stepStreamReveal" in js
        assert "flushFinalMarkdown" in js
        assert "lb-stream-fade" in js
        assert "lb-stream-active" in js
        assert "compareCitationMarkers" in js
        assert "autoResizeComposerInput" in js
        assert "COMPOSER_MAX_HEIGHT_PX = 180" in js
        assert "CONTEXT_UPDATE_INTERVAL_MS = 150" in js
        assert "AUTO_SCROLL_THRESHOLD_PX = 56" in js
        assert "isAutoScrollPinned" in js
        assert "requestAnimationFrame" in js
        assert 'CHAT_MODE_STORAGE_KEY = "lb_chat_mode"' in js
        assert "estimateTokensClient" in js
        assert "THINK_BLOCK_RE" not in js
        assert "lb-scroll-to-bottom" in js
