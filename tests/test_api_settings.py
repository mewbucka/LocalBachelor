"""Settings endpoint tests (roadmap 1.4, architecture section 12).

Covers the task-1.4 subset ``PUT /api/settings``: session-only (401 for
anonymous callers, localized), the theme merge (updates the caller's own
settings row and returns the new value), and loud rejection of an empty body
(422 ``settings.no_settings``) and of unknown keys (422, ``extra="forbid"``).
The full settings surface (GET, typed defaults, masked provider keys, the
settings UI) is tasks 2.1/2.2/2.6.

Task 1.6: a signed-in caller must also send the double-submit
``X-CSRF-Token`` header (the ``lb_csrf`` cookie value) or the middleware
403s; an anonymous caller is rejected by the route's own 401 before any CSRF
check, so those tests stay header-less.

Task 2.2: secret provider keys are Fernet-encrypted at rest. The extra
tests below pin the PUT write semantics (a new value encrypts + stores;
``""`` or the ``***`` mask KEEPs the stored key; the ``__clear__`` token
deletes it), the masked reads (JSON and page), the re-enter state for a
token that does not decrypt (lost/rotated ``settings_key``), and the
rotation script (run in a subprocess against a real temp config + DB).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import load_settings
from app.core.csrf import CSRF_COOKIE
from app.core.secrets import SecretsBox, is_fernet_token
from app.core.settings_registry import CLEAR_TOKEN, MASKED_SENTINEL
from app.main import create_app
from app.models import Base, Setting
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head, write_config


@pytest.fixture()
def app(config_file) -> FastAPI:
    """Seeded instance: admin, alice."""
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    session = application.state.session_factory()
    repo = UserRepository(session, None)
    repo.create("admin", "admin-pass", role="admin")
    repo.create("alice", "alice-pass", role="user")
    session.commit()
    session.close()
    return application


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def page_app(config_file) -> FastAPI:
    """Seeded instance with an en user (alice) and a uk-locale user (petr)."""
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    session = application.state.session_factory()
    repo = UserRepository(session, None)
    repo.create("admin", "admin-pass", role="admin")
    repo.create("alice", "alice-pass", role="user")
    repo.create("petr", "petr-pass", role="user", lang="uk")
    session.commit()
    session.close()
    return application


@pytest.fixture()
def page_client(page_app):
    with TestClient(page_app) as test_client:
        yield test_client


@pytest.fixture()
def fresh_app(config_file) -> FastAPI:
    """Fresh instance (no users)."""
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    return application


@pytest.fixture()
def fresh_client(fresh_app):
    with TestClient(fresh_app) as test_client:
        yield test_client


@pytest.fixture()
def box(config_file):
    """The app's SecretsBox for the fixture config (``settings_key`` ``"b"*48``)."""
    return SecretsBox(load_settings(config_file).settings_key)


# -- auth gate -------------------------------------------------------------------


def test_put_settings_anonymous_401(client):
    response = client.put("/api/settings", json={"theme": "dark"})
    assert response.status_code == 401
    assert response.json()["detail"] == "Not signed in"


def test_put_settings_anonymous_401_localized(client):
    response = client.put(
        "/api/settings", json={"theme": "dark"}, headers={"Accept-Language": "uk"}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Ви не увійшли в систему"


# -- validation ------------------------------------------------------------------


def test_put_settings_empty_body_422(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "No settings provided"


def test_put_settings_unknown_key_422(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"theme": "dark", "bogus": 1},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 422


def test_put_settings_invalid_theme_422(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"theme": "neon"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 422


# -- happy path ------------------------------------------------------------------


def test_put_settings_updates_theme(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"theme": "dark"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 200
    assert response.json() == {"theme": "dark"}


def test_put_settings_persists_to_settings_row(client, app):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    client.put(
        "/api/settings",
        json={"theme": "dark"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert SettingsRepository(session, alice.id, actor=alice).get("theme") == "dark"
    finally:
        session.close()


def test_put_settings_toggles_between_themes(client, app):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    token = client.cookies[CSRF_COOKIE]
    dark = client.put(
        "/api/settings",
        json={"theme": "dark"},
        headers={"X-CSRF-Token": token},
    )
    assert dark.json() == {"theme": "dark"}
    light = client.put(
        "/api/settings",
        json={"theme": "light"},
        headers={"X-CSRF-Token": token},
    )
    assert light.json() == {"theme": "light"}
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert SettingsRepository(session, alice.id, actor=alice).get("theme") == "light"
    finally:
        session.close()


# -- GET /api/settings (roadmap 2.1) --------------------------------------------


def test_get_settings_anonymous_401(client):
    response = client.get("/api/settings")
    assert response.status_code == 401
    assert response.json()["detail"] == "Not signed in"


def test_get_settings_returns_every_registered_key(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    data = client.get("/api/settings").json()
    # A fresh user has no stored values: every key resolves to the code default.
    assert set(data) == {
        "theme",
        "default_chat_mode",
        "show_telemetry_footer",
        "top_k",
        "retrieval_candidates",
        "parent_chunk_expansion",
        "chat_provider",
        "chat_base_url",
        "chat_model_id",
        "chat_api_key",
        "chat_temperature",
        "chat_max_output_tokens",
        "prompt_context_budget",
        "auto_compact_threshold_pct",
        "embedding_provider",
        "embedding_base_url",
        "embedding_model_id",
        "embedding_api_key",
        "embedding_dim",
        "embedding_prefix_query",
        "embedding_prefix_passage",
        "embedding_batch_size",
        "embedding_timeout_s",
        "search_provider",
        "searxng_url",
        "chunk_target_tokens",
        "chunk_overlap_tokens",
        "api_key_status_by_provider",
    }
    assert data["api_key_status_by_provider"]["chat"]["openai_compatible"] == {
        "has_key": False,
        "scope": "code_default",
        "re_enter_required": False,
    }
    assert data["api_key_status_by_provider"]["embed"]["openai_compatible"] == {
        "has_key": False,
        "scope": "code_default",
        "re_enter_required": False,
    }
    assert data["theme"] == {"value": "light", "source": "code_default"}
    assert data["default_chat_mode"] == {"value": "assisted", "source": "code_default"}
    assert data["show_telemetry_footer"] == {"value": True, "source": "code_default"}
    assert data["chat_provider"] == {"value": "openai_compatible", "source": "code_default"}
    assert data["chat_temperature"] == {"value": 0.4, "source": "code_default"}
    assert data["chat_max_output_tokens"] == {"value": 4096, "source": "code_default"}
    assert data["embedding_provider"] == {"value": "openai_compatible", "source": "code_default"}
    assert data["embedding_batch_size"] == {"value": 8, "source": "code_default"}
    assert data["embedding_timeout_s"] == {"value": 300, "source": "code_default"}
    assert data["top_k"] == {"value": 5, "source": "code_default"}
    assert data["retrieval_candidates"] == {"value": 12, "source": "code_default"}
    assert data["parent_chunk_expansion"] == {"value": True, "source": "code_default"}
    # an unset secret reads as null (never a leaked or masked value)
    assert data["chat_api_key"] == {"value": None, "source": "code_default"}


def test_get_settings_reflects_own_value(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    client.put(
        "/api/settings",
        json={"theme": "dark"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    data = client.get("/api/settings").json()
    assert data["theme"] == {"value": "dark", "source": "own"}


def test_get_settings_masks_admin_default_secret(client, app, box):
    # An admin publishes an admin-default API key; a user's read must mask it.
    session = app.state.session_factory()
    try:
        admin = UserRepository(session, None).get_by_username("admin")
        assert admin is not None
        assert SettingsRepository(session, None, actor=admin, secrets=box).set(
            "chat_api_key", "sk-supersecret"
        )
        session.commit()
    finally:
        session.close()
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.get("/api/settings")
    data = response.json()
    assert data["chat_api_key"] == {"value": "***", "source": "admin_default"}
    assert "sk-supersecret" not in response.text


# -- PUT /api/settings (roadmap 2.1, extended) ----------------------------------


def test_put_partial_merge_leaves_other_keys(client, app):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    client.put(
        "/api/settings",
        json={"theme": "dark"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    # A later PUT touching only top_k must not clobber the stored theme.
    client.put(
        "/api/settings",
        json={"top_k": 8},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice)
        assert repo.get("theme") == "dark"
        assert repo.get("top_k") == 8
    finally:
        session.close()


def test_put_multiple_keys_echoes_each(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"theme": "dark", "top_k": 8},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 200
    assert response.json() == {"theme": "dark", "top_k": 8}


def test_put_echoes_secret_masked(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"chat_api_key": "sk-personal"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 200
    assert response.json() == {"chat_api_key": "***"}


def test_put_user_cannot_write_admin_default_403(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"chunk_target_tokens": 800},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 403
    assert response.json()["detail"] == "You do not have permission to change this setting"


def test_put_admin_can_write_admin_default(client):
    client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass"})
    response = client.put(
        "/api/settings",
        json={"chunk_target_tokens": 800, "chunk_overlap_tokens": 120},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 200
    assert response.json() == {"chunk_target_tokens": 800, "chunk_overlap_tokens": 120}


def test_put_cross_field_overlap_gte_target_422(client):
    client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass"})
    response = client.put(
        "/api/settings",
        json={"chunk_target_tokens": 100, "chunk_overlap_tokens": 100},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Chunk overlap must be smaller than the target chunk size"


def test_put_cross_field_checked_against_current_target(client):
    # Admin publishes target=200; a later PUT of only overlap=250 must fail,
    # because the current effective target (200) is below 250.
    client.post("/api/auth/login", json={"username": "admin", "password": "admin-pass"})
    token = client.cookies[CSRF_COOKIE]
    ok = client.put(
        "/api/settings",
        json={"chunk_target_tokens": 200, "chunk_overlap_tokens": 60},
        headers={"X-CSRF-Token": token},
    )
    assert ok.status_code == 200
    bad = client.put(
        "/api/settings",
        json={"chunk_overlap_tokens": 250},
        headers={"X-CSRF-Token": token},
    )
    assert bad.status_code == 422


def test_put_out_of_bounds_422(client):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"top_k": 99},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid value"


# -- GET /settings (page, roadmap 2.1) ------------------------------------------


def test_settings_page_anonymous_redirects_to_login(client):
    response = client.get("/settings", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_settings_page_anonymous_fresh_redirects_to_setup(fresh_client):
    response = fresh_client.get("/settings", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/setup"


def test_settings_page_signed_in_renders_sections(page_client):
    page_client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = page_client.get("/settings")
    assert response.status_code == 200
    html = response.text
    assert 'class="lb-settings"' in html
    for title in (
        "Chat",
        "Embedding model",
        "Search",
        "Document Processing &amp; Retrieval",
        "Interface",
    ):
        assert title in html
    assert "Retrieved passages (top-k)" in html
    assert "Temperature" in html
    assert "Max output tokens" in html
    assert "Embedding batch size" in html
    assert "Embedding timeout (seconds)" in html
    assert "Retrieval candidates" in html
    assert "Parent chunk expansion" in html
    assert "Default chat mode" in html
    assert "Show speed telemetry" in html
    assert "API key" in html
    # a fresh user resolves every key to the code default -> the "Default" badge
    assert "Default" in html
    # editable controls, Save and Test buttons are present (task 2.6)
    assert 'data-test-kind="chat"' in html
    assert 'data-test-kind="embeddings"' in html
    assert 'data-test-kind="search"' in html
    assert "Save" in html
    assert "Test connection" in html
    # non-admin does not see admin-defaults scope tab
    assert "/settings?scope=admin_default" not in html


def test_settings_page_renders_in_uk(page_client):
    page_client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass"})
    response = page_client.get("/settings")
    assert response.status_code == 200
    html = response.text
    for title in (
        "Чат",
        "Embedding-модель",
        "Пошук",
        "Обробка документів та пошук",
        "Інтерфейс",
    ):
        assert title in html
    assert "Фрагментів у контексті (top-k)" in html
    assert "Температура" in html
    assert "Максимум токенів відповіді" in html
    assert "Розмір пакета ембеддингів" in html
    assert "Таймаут ембеддингів (секунди)" in html
    assert "Кандидати пошуку" in html
    assert "Розширення до батьківського чанка" in html
    assert "Типовий режим чату" in html
    assert "Показувати телеметрію швидкості" in html
    assert "Розмірність (dim)" in html
    assert "Розмір чанка (токени)" in html
    assert "Перекриття чанків (токени)" in html
    assert "Налаштування" in html


def test_settings_page_masks_secret_value(page_client, page_app, box):
    # Publish an admin-default API key; the page must show the mask, not the key.
    session = page_app.state.session_factory()
    try:
        admin = UserRepository(session, None).get_by_username("admin")
        assert admin is not None
        assert SettingsRepository(session, None, actor=admin, secrets=box).set(
            "chat_api_key", "sk-page-secret"
        )
        session.commit()
    finally:
        session.close()
    page_client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    html = page_client.get("/settings").text
    assert "sk-page-secret" not in html
    assert "***" in html


# -- task 2.2: secret encryption, keep/clear, re-enter state ----------------------


def _seed_undecryptable_secret(app, username: str) -> None:
    """Store a token the app's box cannot decrypt (lost/rotated settings_key)."""
    lost_box = SecretsBox("a-lost-settings-key")
    session = app.state.session_factory()
    try:
        user = UserRepository(session, None).get_by_username(username)
        assert user is not None
        session.add(
            Setting(
                owner_id=user.id,
                key="chat_api_key",
                value=json.dumps(lost_box.encrypt("sk-lost")),
            )
        )
        session.commit()
    finally:
        session.close()


def test_put_secret_is_encrypted_at_rest(client, app):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.put(
        "/api/settings",
        json={"chat_api_key": "sk-at-rest"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert response.status_code == 200
    assert "sk-at-rest" not in response.text
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        raw = session.scalar(
            select(Setting.value).where(Setting.owner_id == alice.id, Setting.key == "chat_api_key")
        )
        assert raw is not None
        assert "sk-at-rest" not in raw
        assert is_fernet_token(json.loads(raw))
    finally:
        session.close()


def test_get_secret_round_trips_masked(client):
    # PUT stores the key, GET masks it, and a re-PUT of the mask (a
    # resubmitted form) KEEPs the stored key.
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    token = client.cookies[CSRF_COOKIE]
    put = client.put(
        "/api/settings", json={"chat_api_key": "sk-rt"}, headers={"X-CSRF-Token": token}
    )
    assert put.status_code == 200
    assert put.json() == {"chat_api_key": "***"}
    data = client.get("/api/settings").json()
    assert data["chat_api_key"] == {"value": "***", "source": "own"}
    keep = client.put(
        "/api/settings", json={"chat_api_key": "***"}, headers={"X-CSRF-Token": token}
    )
    assert keep.status_code == 200
    assert keep.json() == {"chat_api_key": "***"}
    assert client.get("/api/settings").json()["chat_api_key"] == {"value": "***", "source": "own"}


def test_put_empty_secret_keeps_stored_key(client, app, box):
    # An empty field (an untouched form) must never wipe a stored key.
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    token = client.cookies[CSRF_COOKIE]
    client.put(
        "/api/settings", json={"chat_api_key": "sk-keep-me"}, headers={"X-CSRF-Token": token}
    )
    keep = client.put(
        "/api/settings", json={"chat_api_key": ""}, headers={"X-CSRF-Token": token}
    )
    assert keep.status_code == 200
    assert keep.json() == {"chat_api_key": "***"}
    assert client.get("/api/settings").json()["chat_api_key"] == {"value": "***", "source": "own"}
    # The stored token is untouched: it still decrypts to the original key.
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        raw = session.scalar(
            select(Setting.value).where(Setting.owner_id == alice.id, Setting.key == "chat_api_key")
        )
        assert box.decrypt(json.loads(raw)) == "sk-keep-me"
    finally:
        session.close()


def test_put_clear_token_removes_stored_key(client, app):
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    token = client.cookies[CSRF_COOKIE]
    client.put(
        "/api/settings", json={"chat_api_key": "sk-gone"}, headers={"X-CSRF-Token": token}
    )
    clear = client.put(
        "/api/settings",
        json={"chat_api_key": CLEAR_TOKEN},
        headers={"X-CSRF-Token": token},
    )
    assert clear.status_code == 200
    assert clear.json() == {"chat_api_key": None}
    data = client.get("/api/settings").json()
    assert data["chat_api_key"] == {"value": None, "source": "code_default"}
    # The row is gone from the database.
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        raw = session.scalar(
            select(Setting.value).where(Setting.owner_id == alice.id, Setting.key == "chat_api_key")
        )
        assert raw is None
    finally:
        session.close()


def test_get_undecryptable_secret_offers_re_enter_state(client, app):
    # A token stored under a different settings_key (lost/rotated): the read
    # degrades to null + re_enter_required — never the ciphertext, no crash.
    _seed_undecryptable_secret(app, "alice")
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    response = client.get("/api/settings")
    data = response.json()
    assert data["chat_api_key"] == {"value": None, "source": "own", "re_enter_required": True}
    assert "sk-lost" not in response.text


def test_settings_page_shows_re_enter_prompt(page_client, page_app):
    _seed_undecryptable_secret(page_app, "alice")
    page_client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    html = page_client.get("/settings").text
    assert "sk-lost" not in html
    assert "could not be decrypted" in html


def test_put_overwrites_undecryptable_secret(client, app):
    # After the key is lost, a fresh PUT re-encrypts under the current key:
    # the row is updated in place and the re-enter state is gone.
    _seed_undecryptable_secret(app, "alice")
    client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass"})
    put = client.put(
        "/api/settings",
        json={"chat_api_key": "sk-fresh"},
        headers={"X-CSRF-Token": client.cookies[CSRF_COOKIE]},
    )
    assert put.status_code == 200
    assert put.json() == {"chat_api_key": "***"}
    data = client.get("/api/settings").json()
    assert data["chat_api_key"] == {"value": "***", "source": "own"}


def test_rotation_script_reencrypts_stored_key(tmp_path, base_values):
    # End-to-end rotation: a key stored under the old settings_key is
    # re-encrypted by the script for the new key, then reads back through
    # the app with the new config (both configs share the fixture data_dir,
    # i.e. the same DB file).
    old_values = dict(base_values)
    old_values["settings_key"] = "old-settings-key-for-rotation"
    new_values = dict(base_values)
    new_values["settings_key"] = "new-settings-key-for-rotation"
    old_dir = tmp_path / "old"
    new_dir = tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    old_config = write_config(old_dir, old_values)
    new_config = write_config(new_dir, new_values)

    # Store the key under the OLD key.
    old_app = create_app(old_config)
    Base.metadata.create_all(old_app.state.engine)
    session = old_app.state.session_factory()
    try:
        old_box = SecretsBox(old_app.state.settings.settings_key)
        alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
        assert SettingsRepository(session, alice.id, actor=alice, secrets=old_box).set(
            "chat_api_key", "sk-rotated"
        )
        session.commit()
    finally:
        session.close()
        old_app.state.engine.dispose()

    # Run the rotation script exactly as an operator would (a subprocess).
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "reencrypt_settings_secrets.py"),
            "--config",
            str(new_config),
            "--old-config",
            str(old_config),
        ],
        capture_output=True,
        text=True,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "re-encrypted:    1" in result.stdout
    assert "ORPHANED" not in result.stdout

    # The new config reads the rotated key back.
    new_app = create_app(new_config)
    session = new_app.state.session_factory()
    try:
        new_box = SecretsBox(new_app.state.settings.settings_key)
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice, secrets=new_box)
        assert repo.get("chat_api_key") == "sk-rotated"
        assert repo.secret_state("chat_api_key") == "stored"
        raw = session.scalar(
            select(Setting.value).where(Setting.owner_id == alice.id, Setting.key == "chat_api_key")
        )
        assert "sk-rotated" not in raw
        assert is_fernet_token(json.loads(raw))
    finally:
        session.close()
        new_app.state.engine.dispose()


# -- task 2.6: admin defaults, reset fallback, editable UI, test buttons ------


def _login(test_client: TestClient, username: str, password: str) -> str:
    """Switch sessions cleanly and return the fresh CSRF token."""
    test_client.cookies.clear()
    resp = test_client.post(
        "/api/auth/login", json={"username": username, "password": password}
    )
    assert resp.status_code == 200, resp.text
    return test_client.cookies[CSRF_COOKIE]


def test_admin_defaults_endpoints_auth_and_csrf(client):
    assert client.get("/api/settings/defaults").status_code == 401
    assert client.put("/api/settings/defaults", json={"chat_model_id": "m"}).status_code == 401

    alice_csrf = _login(client, "alice", "alice-pass")
    assert client.get("/api/settings/defaults").status_code == 403
    assert (
        client.put(
            "/api/settings/defaults",
            json={"chat_model_id": "m"},
            headers={"X-CSRF-Token": alice_csrf},
        ).status_code
        == 403
    )

    _login(client, "admin", "admin-pass")
    # Missing CSRF token -> 403
    assert client.put("/api/settings/defaults", json={"chat_model_id": "m"}).status_code == 403


def test_admin_defaults_fallback_and_personal_reset(client):
    # Admin publishes shared defaults (including an encrypted secret).
    admin_csrf = _login(client, "admin", "admin-pass")
    put = client.put(
        "/api/settings/defaults",
        json={
            "chat_base_url": "http://127.0.0.1:8080/v1",
            "chat_model_id": "qwen-default",
            "chat_api_key": "sk-shared-default",
            "top_k": 7,
        },
        headers={"X-CSRF-Token": admin_csrf},
    )
    assert put.status_code == 200
    assert put.json()["chat_api_key"] == "***"
    assert "sk-shared-default" not in put.text

    defaults = client.get("/api/settings/defaults").json()
    assert defaults["chat_model_id"] == {"value": "qwen-default", "source": "admin_default"}
    assert defaults["chat_api_key"] == {"value": "***", "source": "admin_default"}

    # Alice inherits admin defaults.
    alice_csrf = _login(client, "alice", "alice-pass")
    effective = client.get("/api/settings").json()
    assert effective["chat_model_id"] == {"value": "qwen-default", "source": "admin_default"}
    assert effective["chat_api_key"] == {"value": "***", "source": "admin_default"}
    assert effective["top_k"] == {"value": 7, "source": "admin_default"}

    # Alice overrides chat_model_id personally.
    ov = client.put(
        "/api/settings",
        json={"chat_model_id": "qwen-alice"},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert ov.status_code == 200
    assert client.get("/api/settings").json()["chat_model_id"] == {
        "value": "qwen-alice",
        "source": "own",
    }

    # Alice resets her personal override -> falls back to admin_default.
    # Missing CSRF -> 403 first.
    assert client.delete("/api/settings/chat_model_id").status_code == 403
    reset = client.delete(
        "/api/settings/chat_model_id",
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert reset.status_code == 200
    assert reset.json() == {
        "key": "chat_model_id",
        "value": "qwen-default",
        "source": "admin_default",
    }

    # Non-personal or unknown keys cannot be deleted via personal reset.
    assert (
        client.delete(
            "/api/settings/chunk_target_tokens", headers={"X-CSRF-Token": alice_csrf}
        ).status_code
        == 403
    )
    assert (
        client.delete("/api/settings/bogus", headers={"X-CSRF-Token": alice_csrf}).status_code
        == 422
    )


def test_settings_page_admin_scope_and_controls(page_client):
    _login(page_client, "admin", "admin-pass")
    personal_html = page_client.get("/settings").text
    assert "/settings?scope=admin_default" in personal_html
    assert 'data-save-endpoint="/api/settings"' in personal_html
    assert 'href="/admin"' in personal_html

    defaults_html = page_client.get("/settings?scope=admin_default").text
    assert 'data-save-endpoint="/api/settings/defaults"' in defaults_html
    assert 'data-scope="admin_default"' in defaults_html


def test_provider_test_endpoint_auth_csrf_and_validation(client):
    assert client.post("/api/settings/test/chat", json={}).status_code == 401

    csrf = _login(client, "alice", "alice-pass")
    assert client.post("/api/settings/test/chat", json={}).status_code == 403
    assert (
        client.post("/api/settings/test/unknown", json={}, headers={"X-CSRF-Token": csrf})
        .status_code
        == 404
    )
    assert (
        client.post(
            "/api/settings/test/chat",
            json={"scope": "admin_default"},
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/settings/test/chat",
            json={"searxng_url": "http://wrong-section"},
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 422
    )


def test_provider_test_chat_uses_effective_decrypted_secret_and_overrides(client, app):
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"id": "qwen-27b"}]})

    app.state.provider_transport = httpx.MockTransport(handler)

    # Admin configures shared defaults including a secret key.
    admin_csrf = _login(client, "admin", "admin-pass")
    client.put(
        "/api/settings/defaults",
        json={
            "chat_base_url": "http://127.0.0.1:8080/v1",
            "chat_model_id": "qwen-27b",
            "chat_api_key": "sk-inherited-chat",
        },
        headers={"X-CSRF-Token": admin_csrf},
    )

    # Alice tests with empty body -> uses inherited admin defaults & decrypted key.
    alice_csrf = _login(client, "alice", "alice-pass")
    resp = client.post(
        "/api/settings/test/chat",
        json={"chat_api_key": ""},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["message"] == "Connection successful"
    assert "sk-inherited-chat" not in resp.text
    assert seen_auth[-1] == "Bearer sk-inherited-chat"

    # Unsaved override with CLEAR_TOKEN sends no Authorization header and does not persist.
    resp_clear = client.post(
        "/api/settings/test/chat",
        json={"chat_model_id": "missing-model", "chat_api_key": CLEAR_TOKEN},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert resp_clear.status_code == 200
    assert resp_clear.json()["ok"] is False
    assert resp_clear.json()["error"] == "model_not_found"
    assert seen_auth[-1] is None
    # Stored model is still the inherited default.
    assert client.get("/api/settings").json()["chat_model_id"]["value"] == "qwen-27b"


def test_provider_test_chat_tenant_isolation(client, app):
    """User A's personal API key must never leak into User B's test call."""
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    app.state.provider_transport = httpx.MockTransport(handler)

    # Admin stores a PERSONAL key (not admin default).
    admin_csrf = _login(client, "admin", "admin-pass")
    client.put(
        "/api/settings",
        json={"chat_api_key": "sk-admin-personal"},
        headers={"X-CSRF-Token": admin_csrf},
    )

    # Alice tests chat with her own URL/model; she must NOT get admin's personal key.
    alice_csrf = _login(client, "alice", "alice-pass")
    resp = client.post(
        "/api/settings/test/chat",
        json={"chat_base_url": "http://127.0.0.1:8080/v1", "chat_model_id": "m"},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert seen_auth == [None]


def test_provider_test_embeddings_dim_detect_and_mismatch(client, app):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0, 4.0]}]})

    app.state.provider_transport = httpx.MockTransport(handler)
    csrf = _login(client, "alice", "alice-pass")

    ok = client.post(
        "/api/settings/test/embeddings",
        json={
            "embedding_base_url": "http://127.0.0.1:8081/v1",
            "embedding_model_id": "bge-m3.gguf",
            "embedding_dim": 0,
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert ok.status_code == 200
    assert ok.json()["ok"] is True
    assert ok.json()["dim"] == 4

    mismatch = client.post(
        "/api/settings/test/embeddings",
        json={
            "embedding_base_url": "http://127.0.0.1:8081/v1",
            "embedding_model_id": "bge-m3.gguf",
            "embedding_dim": 768,
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert mismatch.status_code == 200
    assert mismatch.json()["ok"] is False
    assert mismatch.json()["error"] == "dim_mismatch"
    assert mismatch.json()["dim"] == 4


def test_provider_test_search_duckduckgo_and_searxng_localized(page_client, page_app):
    def handler(request: httpx.Request) -> httpx.Response:
        if "/search" in request.url.path:
            return httpx.Response(
                200,
                json={"results": [{"title": "T", "url": "https://example.org", "content": "S"}]},
            )
        return httpx.Response(202, text="<html>challenge</html>")

    page_app.state.provider_transport = httpx.MockTransport(handler)

    # Petr uses Ukrainian locale (uk).
    csrf = _login(page_client, "petr", "petr-pass")

    ddg = page_client.post(
        "/api/settings/test/search",
        json={"search_provider": "duckduckgo"},
        headers={"X-CSRF-Token": csrf},
    )
    assert ddg.status_code == 200
    assert ddg.json()["ok"] is False
    assert ddg.json()["error"] == "blocked"
    assert ddg.json()["message"] == "Запит заблоковано провайдером"

    sx = page_client.post(
        "/api/settings/test/search",
        json={"search_provider": "searxng", "searxng_url": "http://127.0.0.1:8888"},
        headers={"X-CSRF-Token": csrf},
    )
    assert sx.status_code == 200
    assert sx.json()["ok"] is True
    assert sx.json()["message"] == "З'єднання успішне"


def test_settings_url_normalization_and_model_discovery(client, app):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200, json={"data": [{"id": "llama-server-model.gguf"}, {"id": "alt.gguf"}]}
            )
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}
        )

    app.state.provider_transport = httpx.MockTransport(handler)
    csrf = _login(client, "alice", "alice-pass")

    # Saving schemeless URLs normalizes them with http://.
    saved = client.put(
        "/api/settings",
        json={
            "chat_base_url": "192.168.1.100:8080/v1/",
            "embedding_base_url": "192.168.1.100:8081/v1",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert saved.status_code == 200
    assert saved.json() == {
        "chat_base_url": "http://192.168.1.100:8080/v1",
        "embedding_base_url": "http://192.168.1.100:8081/v1",
    }

    # Test chat with empty model_id discovers models instead of failing not_configured.
    chat_test = client.post(
        "/api/settings/test/chat",
        json={"chat_base_url": "192.168.1.100:8080/v1", "chat_model_id": ""},
        headers={"X-CSRF-Token": csrf},
    )
    assert chat_test.status_code == 200
    chat_data = chat_test.json()
    assert chat_data["ok"] is True
    assert chat_data["model_id"] == "llama-server-model.gguf"
    assert chat_data["models"] == ["llama-server-model.gguf", "alt.gguf"]

    # Test embeddings with empty model_id discovers models and probes dim.
    emb_test = client.post(
        "/api/settings/test/embeddings",
        json={"embedding_base_url": "192.168.1.100:8081/v1", "embedding_model_id": ""},
        headers={"X-CSRF-Token": csrf},
    )
    assert emb_test.status_code == 200
    emb_data = emb_test.json()
    assert emb_data["ok"] is True
    assert emb_data["model_id"] == "llama-server-model.gguf"
    assert emb_data["dim"] == 3
    assert emb_data["models"] == ["llama-server-model.gguf", "alt.gguf"]

    # Settings page renders datalists and Fetch models buttons.
    html = client.get("/settings").text
    assert 'id="datalist-chat_model_id"' in html
    assert 'id="datalist-embedding_model_id"' in html
    assert 'data-fetch-kind="chat"' in html
    assert 'data-fetch-kind="embeddings"' in html
    assert "Fetch models" in html


# -- per-provider encrypted API key persistence & masked saved-key UI ---------


def test_per_provider_api_keys_survive_switching_for_chat_and_embeddings(client, app):
    """Saving key A -> switching to B (with key B or none) -> switching back preserves key A."""
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            {
                "url": str(request.url),
                "authorization": request.headers.get("authorization") or "",
                "x-goog-api-key": request.headers.get("x-goog-api-key") or "",
            }
        )
        if "generativelanguage.googleapis.com" in str(request.url):
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-2.5-flash",
                                "displayName": "Gemini 2.5 Flash",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/text-embedding-004",
                                "displayName": "Text Embedding 004",
                                "supportedGenerationMethods": ["embedContent"],
                            },
                        ]
                    },
                )
            if ":embedContent" in request.url.path:
                return httpx.Response(200, json={"embedding": {"values": [1.0, 0.0, 0.0]}})
            return httpx.Response(200, json={"candidates": []})
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}
            )
        if "/models" in request.url.path:
            return httpx.Response(
                200,
                json={"data": [{"id": "openai/gpt-4.1-mini"}, {"id": "text-embedding-3-small"}]},
            )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
        )

    app.state.provider_transport = httpx.MockTransport(handler)
    csrf = _login(client, "alice", "alice-pass")

    # 1. Save OpenRouter chat key A.
    r1 = client.put(
        "/api/settings",
        json={
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_model_id": "openai/gpt-4.1-mini",
            "chat_api_key": "sk-or-alpha",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert r1.status_code == 200
    assert r1.json()["chat_api_key"] == "***"
    assert "sk-or-alpha" not in r1.text

    # 2. Switch to Google with key B.
    r2 = client.put(
        "/api/settings",
        json={
            "chat_provider": "google",
            "chat_base_url": "https://generativelanguage.googleapis.com/v1beta",
            "chat_model_id": "gemini-2.5-flash",
            "chat_api_key": "goog-beta-key",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert r2.status_code == 200
    assert "goog-beta-key" not in r2.text

    # Both OpenRouter and Google report has_key=True in metadata.
    s_resp = client.get("/api/settings")
    assert "sk-or-alpha" not in s_resp.text
    assert "goog-beta-key" not in s_resp.text
    status_chat = s_resp.json()["api_key_status_by_provider"]["chat"]
    assert status_chat["openrouter"] == {
        "has_key": True,
        "scope": "own",
        "re_enter_required": False,
    }
    assert status_chat["google"] == {
        "has_key": True,
        "scope": "own",
        "re_enter_required": False,
    }
    assert status_chat["openai_compatible"]["has_key"] is False

    # 3. Switch to keyless local openai_compatible (no key submitted).
    r3 = client.put(
        "/api/settings",
        json={
            "chat_provider": "openai_compatible",
            "chat_base_url": "http://127.0.0.1:8080/v1",
            "chat_model_id": "openai/gpt-4.1-mini",
            "chat_api_key": "",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert r3.status_code == 200
    assert r3.json()["chat_api_key"] is None
    assert client.get("/api/settings").json()["chat_api_key"] == {
        "value": None,
        "source": "code_default",
    }

    # Test local provider -> sends NO Authorization header (keys A & B do not bleed over).
    seen_headers.clear()
    t_local = client.post(
        "/api/settings/test/chat",
        json={},
        headers={"X-CSRF-Token": csrf},
    )
    assert t_local.status_code == 200
    assert t_local.json()["ok"] is True
    assert seen_headers and seen_headers[-1]["authorization"] == ""

    # Unsaved provider dropdown test/models for openrouter resolves saved key A automatically!
    seen_headers.clear()
    m_or = client.post(
        "/api/settings/models/chat",
        json={
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_api_key": "",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert m_or.status_code == 200
    assert m_or.json()["ok"] is True
    assert seen_headers[-1]["authorization"] == "Bearer sk-or-alpha"

    # 4. Switch back to OpenRouter with untouched masked sentinel -> key A is still active & intact.
    r4 = client.put(
        "/api/settings",
        json={
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_model_id": "openai/gpt-4.1-mini",
            "chat_api_key": MASKED_SENTINEL,
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert r4.status_code == 200
    assert r4.json()["chat_api_key"] == "***"
    seen_headers.clear()
    t_or = client.post(
        "/api/settings/test/chat",
        json={"chat_api_key": MASKED_SENTINEL},
        headers={"X-CSRF-Token": csrf},
    )
    assert t_or.status_code == 200
    assert seen_headers[0]["authorization"] == "Bearer sk-or-alpha"

    # 5. Same per-provider persistence for embeddings (openai -> google -> openai).
    assert (
        client.put(
            "/api/settings",
            json={
                "embedding_provider": "openai",
                "embedding_base_url": "https://api.openai.com/v1",
                "embedding_model_id": "text-embedding-3-small",
                "embedding_api_key": "sk-emb-openai",
            },
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 200
    )
    assert (
        client.put(
            "/api/settings",
            json={
                "embedding_provider": "google",
                "embedding_base_url": "https://generativelanguage.googleapis.com/v1beta",
                "embedding_model_id": "text-embedding-004",
                "embedding_api_key": "goog-emb-key",
            },
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 200
    )
    assert (
        client.put(
            "/api/settings",
            json={
                "embedding_provider": "openai",
                "embedding_base_url": "https://api.openai.com/v1",
                "embedding_model_id": "text-embedding-3-small",
                "embedding_api_key": "",
            },
            headers={"X-CSRF-Token": csrf},
        ).status_code
        == 200
    )
    seen_headers.clear()
    t_emb = client.post(
        "/api/settings/test/embeddings",
        json={},
        headers={"X-CSRF-Token": csrf},
    )
    assert t_emb.status_code == 200
    assert t_emb.json()["ok"] is True
    assert seen_headers[-1]["authorization"] == "Bearer sk-emb-openai"
    emb_meta = client.get("/api/settings").json()["api_key_status_by_provider"]["embed"]
    assert emb_meta["openai"]["has_key"] is True
    assert emb_meta["google"]["has_key"] is True


def test_clear_provider_b_key_does_not_affect_provider_a_key(client, app, box):
    """Clearing Provider B's API key leaves Provider A's encrypted key intact."""
    csrf = _login(client, "alice", "alice-pass")
    client.put(
        "/api/settings",
        json={"chat_provider": "openrouter", "chat_api_key": "sk-keep-openrouter"},
        headers={"X-CSRF-Token": csrf},
    )
    client.put(
        "/api/settings",
        json={"chat_provider": "google", "chat_api_key": "sk-clear-google"},
        headers={"X-CSRF-Token": csrf},
    )

    # Clear Google while Google is selected.
    clr = client.put(
        "/api/settings?provider=google",
        json={"chat_api_key": CLEAR_TOKEN},
        headers={"X-CSRF-Token": csrf},
    )
    assert clr.status_code == 200
    assert clr.json() == {"chat_api_key": None}

    meta = client.get("/api/settings").json()["api_key_status_by_provider"]["chat"]
    assert meta["google"] == {
        "has_key": False,
        "scope": "code_default",
        "re_enter_required": False,
    }
    assert meta["openrouter"] == {
        "has_key": True,
        "scope": "own",
        "re_enter_required": False,
    }

    # Verify OpenRouter's key in DB still decrypts to original value.
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice, secrets=box)
        assert repo.get_provider_secret("chat_api_key", "openrouter") == "sk-keep-openrouter"
        assert repo.get_provider_secret("chat_api_key", "google") is None
    finally:
        session.close()


def test_masked_sentinel_ui_rendering_and_preservation_en_uk(page_client, page_app, box):
    """Settings UI pre-fills 28-dot masked sentinel without ever leaking plaintext keys."""
    csrf_en = _login(page_client, "alice", "alice-pass")
    page_client.put(
        "/api/settings",
        json={"chat_provider": "openrouter", "chat_api_key": "sk-ui-topsecret-en"},
        headers={"X-CSRF-Token": csrf_en},
    )

    # Submitting untouched masked sentinel preserves the real encrypted key.
    keep_res = page_client.put(
        "/api/settings",
        json={"chat_provider": "openrouter", "chat_api_key": MASKED_SENTINEL},
        headers={"X-CSRF-Token": csrf_en},
    )
    assert keep_res.status_code == 200
    assert keep_res.json()["chat_api_key"] == "***"

    html_en = page_client.get("/settings").text
    assert "sk-ui-topsecret-en" not in html_en
    assert f'value="{MASKED_SENTINEL}"' in html_en
    assert 'data-masked-saved="true"' in html_en
    assert "Key saved (leave empty to keep unchanged)" in html_en
    assert 'id="api-key-status-by-provider"' in html_en
    assert "syncSecretRowForProvider" in html_en

    # Verify DB still decrypts to original key (NOT the 28-dot sentinel).
    session = page_app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice, secrets=box)
        assert repo.get_provider_secret("chat_api_key", "openrouter") == "sk-ui-topsecret-en"
    finally:
        session.close()

    # Ukrainian user (petr): verify tenant isolation (cannot see Alice's key) and UK UI text.
    csrf_uk = _login(page_client, "petr", "petr-pass")
    uk_before = page_client.get("/settings")
    assert "sk-ui-topsecret-en" not in uk_before.text
    uk_meta = page_client.get("/api/settings").json()["api_key_status_by_provider"]["chat"]
    assert uk_meta["openrouter"]["has_key"] is False

    page_client.put(
        "/api/settings",
        json={"chat_provider": "openrouter", "chat_api_key": "sk-ui-topsecret-uk"},
        headers={"X-CSRF-Token": csrf_uk},
    )
    html_uk = page_client.get("/settings").text
    assert "sk-ui-topsecret-uk" not in html_uk
    assert f'value="{MASKED_SENTINEL}"' in html_uk
    assert 'data-masked-saved="true"' in html_uk
    assert "Ключ збережено (залиште порожнім, щоб не змінювати)" in html_uk
    assert "Очистити" in html_uk
    assert "Особисте" in html_uk


def test_per_provider_keys_admin_defaults_and_tenant_isolation(page_client, page_app):
    """Admin defaults apply per provider; User A's personal keys never leak to User B."""
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"data": [{"id": "m"}]})

    page_app.state.provider_transport = httpx.MockTransport(handler)

    # Admin stores shared admin-default key for OpenRouter.
    admin_csrf = _login(page_client, "admin", "admin-pass")
    assert (
        page_client.put(
            "/api/settings/defaults",
            json={
                "chat_provider": "openrouter",
                "chat_api_key": "sk-admin-shared-or",
            },
            headers={"X-CSRF-Token": admin_csrf},
        ).status_code
        == 200
    )

    # Alice stores a personal key for OpenAI and overrides OpenRouter personally.
    alice_csrf = _login(page_client, "alice", "alice-pass")
    assert (
        page_client.put(
            "/api/settings",
            json={"chat_provider": "openai", "chat_api_key": "sk-alice-openai"},
            headers={"X-CSRF-Token": alice_csrf},
        ).status_code
        == 200
    )
    assert (
        page_client.put(
            "/api/settings",
            json={"chat_provider": "openrouter", "chat_api_key": "sk-alice-or"},
            headers={"X-CSRF-Token": alice_csrf},
        ).status_code
        == 200
    )

    # Petr (User B) inherits admin-default OpenRouter key, NEVER sees Alice's keys.
    petr_csrf = _login(page_client, "petr", "petr-pass")
    petr_get = page_client.get("/api/settings")
    assert "sk-alice-openai" not in petr_get.text
    assert "sk-alice-or" not in petr_get.text
    assert "sk-admin-shared-or" not in petr_get.text
    petr_meta = petr_get.json()["api_key_status_by_provider"]["chat"]
    assert petr_meta["openrouter"] == {
        "has_key": True,
        "scope": "admin_default",
        "re_enter_required": False,
    }
    assert petr_meta["openai"] == {
        "has_key": False,
        "scope": "code_default",
        "re_enter_required": False,
    }

    seen_auth.clear()
    page_client.post(
        "/api/settings/test/chat",
        json={"chat_provider": "openai", "chat_base_url": "https://api.openai.com/v1"},
        headers={"X-CSRF-Token": petr_csrf},
    )
    assert seen_auth == [None]


def test_legacy_single_row_api_key_migrates_seamlessly_on_provider_switch(client, app, box):
    """Existing single chat_api_key row migrates to its provider on switch without data loss."""
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice, secrets=box)
        repo.set("chat_provider", "openrouter")
        repo.set("chat_api_key", "sk-legacy-openrouter")
        session.commit()
    finally:
        session.close()

    csrf = _login(client, "alice", "alice-pass")
    before = client.get("/api/settings").json()
    assert before["chat_api_key"] == {"value": "***", "source": "own"}
    assert before["api_key_status_by_provider"]["chat"]["openrouter"]["has_key"] is True
    assert before["api_key_status_by_provider"]["chat"]["google"]["has_key"] is False

    # Switch to google (no key) -> legacy key migrates to chat_api_key:openrouter.
    client.put(
        "/api/settings",
        json={"chat_provider": "google", "chat_api_key": ""},
        headers={"X-CSRF-Token": csrf},
    )
    after_switch = client.get("/api/settings").json()
    assert after_switch["chat_api_key"] == {"value": None, "source": "code_default"}
    assert after_switch["api_key_status_by_provider"]["chat"]["openrouter"]["has_key"] is True
    assert after_switch["api_key_status_by_provider"]["chat"]["google"]["has_key"] is False

    # Switch back to openrouter -> legacy key still decrypts cleanly.
    client.put(
        "/api/settings",
        json={"chat_provider": "openrouter", "chat_api_key": ""},
        headers={"X-CSRF-Token": csrf},
    )
    session = app.state.session_factory()
    try:
        alice = UserRepository(session, None).get_by_username("alice")
        assert alice is not None
        repo = SettingsRepository(session, alice.id, actor=alice, secrets=box)
        assert repo.get_provider_secret("chat_api_key", "openrouter") == "sk-legacy-openrouter"
    finally:
        session.close()
