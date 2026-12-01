"""Tests for Commit 3: Python >=3.12,<3.15, install.sh, and 3-step Setup Wizard."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.core.auth import SESSION_COOKIE
from app.core.csrf import CSRF_COOKIE
from app.core.secrets import is_fernet_token
from app.main import create_app
from app.models import Base, Setting
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head

REPO_ROOT = Path(__file__).resolve().parent.parent


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


# -- 1. Python version constraint & Linux installer script -------------------


def test_pyproject_allows_python_312_through_314() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["requires-python"] == ">=3.12,<3.15"


def test_install_script_contains_required_install_and_update_flows() -> None:
    script_path = REPO_ROOT / "scripts" / "install.sh"
    assert script_path.is_file()
    raw = script_path.read_bytes()
    assert b"\r\n" not in raw, "scripts/install.sh must use LF line endings"
    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "--update" in text
    assert "Fernet.generate_key()" in text
    assert "secrets.token_urlsafe(32)" in text
    assert "chmod 600 config.yaml" in text
    assert ".venv/bin/alembic upgrade head" in text
    assert "local-bachelor" in text
    assert "/healthz" in text
    assert "astral.sh/uv/install.sh" in text


# -- 2. 3-Step First-Run Setup Wizard ----------------------------------------


@pytest.fixture()
def fresh_app(config_file):
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    return application


@pytest.fixture()
def fresh_client(fresh_app):
    with TestClient(fresh_app) as test_client:
        yield test_client


def test_setup_wizard_renders_three_steps_en_and_uk(fresh_client: TestClient) -> None:
    en_html = fresh_client.get("/setup").text
    assert 'id="lb-setup-wizard"' in en_html
    assert 'data-wizard-step="1"' in en_html
    assert 'data-wizard-step="2"' in en_html
    assert 'data-wizard-step="3"' in en_html
    assert 'data-setup-theme="light"' in en_html
    assert 'data-setup-theme="dark"' in en_html
    assert 'data-setup-fetch="chat"' in en_html
    assert 'data-setup-test="chat"' in en_html
    assert 'data-setup-fetch="embeddings"' in en_html
    assert 'data-setup-test="embeddings"' in en_html
    assert 'value="65536"' in en_html
    assert "OpenRouter" in en_html
    assert "Ollama" in en_html
    assert "Anthropic (Claude)" in en_html

    uk_html = fresh_client.get("/setup", headers={"Accept-Language": "uk"}).text
    assert "Обліковий запис" in uk_html
    assert "Модель чату" in uk_html
    assert "Ембеддинги та контекст" in uk_html
    assert "Пропустити" in uk_html
    assert "Світла" in uk_html
    assert "Темна" in uk_html


def test_setup_wizard_pre_setup_models_test_and_full_3_step_completion(
    fresh_client: TestClient, fresh_app
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "openai/gpt-5", "name": "GPT-5", "context_length": 256000},
                        {"id": "deepseek/deepseek-r1:free", "name": "R1 Free"},
                    ]
                },
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=(
                    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
            )
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]}]},
            )
        return httpx.Response(404)

    fresh_app.state.provider_transport = httpx.MockTransport(handler)

    # Mint lb_csrf cookie on GET /setup.
    assert fresh_client.get("/setup").status_code == 200
    csrf = _csrf(fresh_client)

    # Pre-setup /api/setup/* requires double-submit CSRF header.
    no_csrf = fresh_client.post(
        "/api/setup/models/chat",
        json={"chat_provider": "openrouter"},
    )
    assert no_csrf.status_code == 403

    # Pre-setup model listing works and never leaks API keys.
    models_resp = fresh_client.post(
        "/api/setup/models/chat",
        json={"chat_provider": "openrouter", "chat_api_key": "sk-or-wizard-secret"},
        headers={"X-CSRF-Token": csrf},
    )
    assert models_resp.status_code == 200
    mdata = models_resp.json()
    assert mdata["ok"] is True
    assert [m["id"] for m in mdata["models"]] == ["openai/gpt-5", "deepseek/deepseek-r1:free"]
    assert "sk-or-wizard-secret" not in models_resp.text

    # Pre-setup chat & embedding tests work.
    chat_test = fresh_client.post(
        "/api/setup/test/chat",
        json={
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_model_id": "openai/gpt-5",
            "chat_api_key": "sk-or-wizard-secret",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert chat_test.status_code == 200
    assert chat_test.json()["ok"] is True
    assert "sk-or-wizard-secret" not in chat_test.text

    emb_test = fresh_client.post(
        "/api/setup/test/embeddings",
        json={
            "embedding_provider": "openai_compatible",
            "embedding_base_url": "127.0.0.1:8081/v1",
            "embedding_model_id": "bge-m3.gguf",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert emb_test.status_code == 200
    assert emb_test.json()["ok"] is True
    assert emb_test.json()["dim"] == 4

    # Submit full 3-step wizard.
    submit = fresh_client.post(
        "/setup",
        data={
            "csrf_token": csrf,
            "username": "founder",
            "password": "very-strong-password",
            "lang": "uk",
            "theme": "dark",
            "skip_chat": "0",
            "chat_provider": "openrouter",
            "chat_base_url": "https://openrouter.ai/api/v1",
            "chat_model_id": "openai/gpt-5",
            "chat_api_key": "sk-or-wizard-secret",
            "skip_embeddings": "0",
            "embedding_provider": "openai_compatible",
            "embedding_base_url": "127.0.0.1:8081/v1",
            "embedding_model_id": "bge-m3.gguf",
            "embedding_api_key": "sk-emb-secret",
            "prompt_context_budget": "131072",
        },
        follow_redirects=False,
    )
    assert submit.status_code == 303
    assert submit.headers["location"] == "/"
    assert SESSION_COOKIE in submit.headers.get("set-cookie", "")

    # Verify Admin Defaults saved & encrypted via Fernet in DB.
    session = fresh_app.state.session_factory()
    try:
        user = UserRepository(session, None).get_by_username("founder")
        assert user is not None and user.role == "admin" and user.lang == "uk"
        rows = {
            row.key: row.value
            for row in session.scalars(select(Setting).where(Setting.owner_id.is_(None)))
        }
        assert json.loads(rows["theme"]) == "dark"
        assert json.loads(rows["chat_provider"]) == "openrouter"
        assert json.loads(rows["chat_base_url"]) == "https://openrouter.ai/api/v1"
        assert json.loads(rows["chat_model_id"]) == "openai/gpt-5"
        assert json.loads(rows["embedding_base_url"]) == "http://127.0.0.1:8081/v1"
        assert json.loads(rows["embedding_model_id"]) == "bge-m3.gguf"
        assert json.loads(rows["prompt_context_budget"]) == 131072

        # Both API keys are Fernet-encrypted at rest (never plaintext!).
        assert "sk-or-wizard-secret" not in rows["chat_api_key"]
        assert is_fernet_token(json.loads(rows["chat_api_key"]))
        assert "sk-emb-secret" not in rows["embedding_api_key"]
        assert is_fernet_token(json.loads(rows["embedding_api_key"]))
    finally:
        session.close()

    # Signed-in admin sees inherited Admin Defaults with masked secrets.
    settings_resp = fresh_client.get("/api/settings")
    assert settings_resp.status_code == 200
    sdata = settings_resp.json()
    assert sdata["chat_provider"] == {"value": "openrouter", "source": "admin_default"}
    assert sdata["chat_api_key"] == {"value": "***", "source": "admin_default"}
    assert sdata["embedding_api_key"] == {"value": "***", "source": "admin_default"}
    assert sdata["prompt_context_budget"] == {"value": 131072, "source": "admin_default"}

    # Security lock after setup: wizard page redirects, pre-setup APIs answer 409!
    assert fresh_client.get("/setup", follow_redirects=False).status_code == 303
    new_csrf = _csrf(fresh_client)
    assert (
        fresh_client.post(
            "/api/setup/models/chat",
            json={"chat_provider": "openrouter"},
            headers={"X-CSRF-Token": new_csrf},
        ).status_code
        == 409
    )
    assert (
        fresh_client.post(
            "/api/setup/test/chat",
            json={"chat_provider": "openrouter"},
            headers={"X-CSRF-Token": new_csrf},
        ).status_code
        == 409
    )


def test_setup_wizard_skipping_steps_2_and_3(fresh_client: TestClient, fresh_app) -> None:
    fresh_client.get("/setup")
    csrf = _csrf(fresh_client)

    submit = fresh_client.post(
        "/setup",
        data={
            "csrf_token": csrf,
            "username": "minimal_admin",
            "password": "minimal-password",
            "lang": "en",
            "theme": "light",
            "skip_chat": "1",
            "chat_provider": "openrouter",
            "chat_api_key": "should-not-save",
            "skip_embeddings": "1",
            "embedding_base_url": "http://127.0.0.1:8081/v1",
        },
        follow_redirects=False,
    )
    assert submit.status_code == 303
    assert submit.headers["location"] == "/"

    # Skipped steps did NOT persist chat/embedding provider defaults.
    sdata = fresh_client.get("/api/settings").json()
    assert sdata["chat_api_key"] == {"value": None, "source": "code_default"}
    assert sdata["chat_provider"] == {"value": "openai_compatible", "source": "code_default"}
    assert sdata["embedding_base_url"] == {"value": "", "source": "code_default"}
    assert sdata["prompt_context_budget"] == {"value": 65536, "source": "code_default"}
