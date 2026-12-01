"""Admin-only system prompt template editor API & UI tests (roadmap 5.6)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base
from app.repositories.users import UserRepository
from app.services.prompts import DEFAULT_SYSTEM_PROMPTS, PROTECTED_PLACEHOLDERS
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def _seed_admin_app(config_file):
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)
    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        u_repo.create("admin", "admin-pass-1", role="admin", lang="en")
        u_repo.create("admin_uk", "admin-pass-2", role="admin", lang="uk")
        u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        session.commit()
    finally:
        session.close()
    return app


def test_admin_prompt_editor_auth_validation_save_and_reset(config_file):
    app = _seed_admin_app(config_file)
    with TestClient(app) as client:
        # Anonymous -> 401.
        assert client.get("/api/admin/prompts").status_code == 401

        # Non-admin -> 403 on GET, PUT, POST reset.
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        assert client.get("/api/admin/prompts").status_code == 403
        assert (
            client.put(
                "/api/admin/prompts/sources_only",
                json={"template": "x {{sources}} {{notes}}"},
                headers={"X-CSRF-Token": _csrf(client)},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/admin/prompts/sources_only/reset",
                headers={"X-CSRF-Token": _csrf(client)},
            ).status_code
            == 403
        )

        # Admin GET returns both templates and protected placeholders.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass-1"})
        res_get = client.get("/api/admin/prompts")
        assert res_get.status_code == 200
        items = {item["mode"]: item for item in res_get.json()}
        assert set(items) == {"sources_only", "assisted"}
        assert items["sources_only"]["protected_placeholders"] == list(PROTECTED_PLACEHOLDERS)
        assert items["sources_only"]["is_custom"] is False

        # Missing CSRF -> 403.
        assert (
            client.put(
                "/api/admin/prompts/sources_only",
                json={"template": "Valid {{sources}} {{notes}}"},
            ).status_code
            == 403
        )

        # Missing protected placeholder -> 422 localized error naming the missing placeholder.
        bad = client.put(
            "/api/admin/prompts/sources_only",
            json={"template": "Only sources {{sources}} no notes here"},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert bad.status_code == 422
        assert "{{notes}}" in bad.json()["detail"]

        # Valid custom template saves and bumps version.
        custom_tpl = "Strict admin prompt.\nSources:\n{{sources}}\nNotes:\n{{notes}}"
        ok = client.put(
            "/api/admin/prompts/sources_only",
            json={"template": custom_tpl},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert ok.status_code == 200
        saved = ok.json()
        assert saved["is_custom"] is True
        assert saved["version"] == 2
        assert saved["template"] == custom_tpl

        # Admin HTML page renders the editor in EN and UK.
        html_en = client.get("/admin").text
        assert 'id="lb-admin-prompts"' in html_en
        assert "System prompt templates" in html_en
        assert "Strict admin prompt." in html_en

        # Reset restores default template.
        reset_res = client.post(
            "/api/admin/prompts/sources_only/reset",
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert reset_res.status_code == 200
        assert reset_res.json()["is_custom"] is False
        assert reset_res.json()["version"] == 1
        assert reset_res.json()["template"] == DEFAULT_SYSTEM_PROMPTS["sources_only"]

        # Ukrainian admin page renders localized prompt editor labels.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "admin_uk", "password": "admin-pass-2"})
        html_uk = client.get("/admin").text
        assert "Шаблони системних промптів" in html_uk
        assert "Скинути до типового" in html_uk
