"""Projects CRUD API + left-pane UI tests (roadmap 3.2, architecture §11, §12)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.csrf import CSRF_COOKIE
from app.main import create_app
from app.models import Base
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


@pytest.fixture()
def app(config_file) -> FastAPI:
    application = create_app(config_file)
    Base.metadata.create_all(application.state.engine)
    stamp_alembic_head(application.state.engine)
    session = application.state.session_factory()
    repo = UserRepository(session, None)
    repo.create("admin", "admin-pass", role="admin")
    repo.create("alice", "alice-pass", role="user")
    repo.create("bob", "bob-pass", role="user", lang="uk")
    session.commit()
    session.close()
    return application


@pytest.fixture()
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def _login(client: TestClient, username: str, password: str) -> str:
    client.cookies.clear()
    res = client.post("/api/auth/login", json={"username": username, "password": password})
    assert res.status_code == 200
    return client.cookies[CSRF_COOKIE]


def test_projects_api_requires_auth_and_csrf(client):
    assert client.get("/api/projects").status_code == 401
    assert client.post("/api/projects", json={"name": "P"}).status_code == 401
    assert client.get("/api/projects/1").status_code == 401
    assert client.patch("/api/projects/1", json={"name": "P2"}).status_code == 401
    assert client.delete("/api/projects/1").status_code == 401

    _login(client, "alice", "alice-pass")
    # Signed in without CSRF header -> 403.
    assert client.post("/api/projects", json={"name": "P"}).status_code == 403


def test_projects_crud_and_tenant_isolation_over_http(client):
    alice_csrf = _login(client, "alice", "alice-pass")

    # Validation: empty name -> 422 localized.
    bad = client.post(
        "/api/projects", json={"name": "   "}, headers={"X-CSRF-Token": alice_csrf}
    )
    assert bad.status_code == 422

    # Create project.
    created = client.post(
        "/api/projects",
        json={"name": "Thesis Draft"},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert created.status_code == 201
    proj = created.json()
    assert proj["name"] == "Thesis Draft"
    pid = proj["id"]

    # List & Get.
    assert [p["id"] for p in client.get("/api/projects").json()] == [pid]
    assert client.get(f"/api/projects/{pid}").json()["name"] == "Thesis Draft"

    # Left pane UI renders the project link and workspace page renders cleanly.
    home_html = client.get("/").text
    assert f'href="/projects/{pid}"' in home_html
    assert "Thesis Draft" in home_html
    assert 'id="lb-project-create-form"' in home_html

    proj_page = client.get(f"/projects/{pid}")
    assert proj_page.status_code == 200
    assert "Thesis Draft" in proj_page.text
    assert "Sources" in proj_page.text

    # Rename.
    patched = client.patch(
        f"/api/projects/{pid}",
        json={"name": "Final Thesis"},
        headers={"X-CSRF-Token": alice_csrf},
    )
    assert patched.status_code == 200
    assert patched.json()["name"] == "Final Thesis"

    # A≠B isolation: Bob (and Admin) cannot see, rename, delete, or open Alice's project.
    for other_user, other_pass in (("bob", "bob-pass"), ("admin", "admin-pass")):
        csrf = _login(client, other_user, other_pass)
        assert client.get("/api/projects").json() == []
        assert client.get(f"/api/projects/{pid}").status_code == 404
        assert client.get(f"/projects/{pid}").status_code == 404
        assert (
            client.patch(
                f"/api/projects/{pid}",
                json={"name": "Stolen"},
                headers={"X-CSRF-Token": csrf},
            ).status_code
            == 404
        )
        assert (
            client.delete(
                f"/api/projects/{pid}",
                headers={"X-CSRF-Token": csrf},
            ).status_code
            == 404
        )

    # Ukrainian locale for Bob's own project workspace.
    bob_csrf = _login(client, "bob", "bob-pass")
    bob_created = client.post(
        "/api/projects",
        json={"name": "Карпатські ведмеді"},
        headers={"X-CSRF-Token": bob_csrf},
    )
    assert bob_created.status_code == 201
    bob_page = client.get(f"/projects/{bob_created.json()['id']}")
    assert bob_page.status_code == 200
    assert "Джерела" in bob_page.text
    assert "Перейменувати" in bob_page.text

    # Alice deletes her own project.
    alice_csrf = _login(client, "alice", "alice-pass")
    deleted = client.delete(
        f"/api/projects/{pid}", headers={"X-CSRF-Token": alice_csrf}
    )
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "id": pid}
    assert client.get(f"/api/projects/{pid}").status_code == 404


def test_project_create_form_redirects_to_new_project(client):
    csrf = _login(client, "alice", "alice-pass")
    res = client.post(
        "/api/projects",
        data={"name": "Direct Redirect Project", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert res.status_code == 303
    projects = client.get("/api/projects").json()
    assert len(projects) == 1
    assert res.headers["location"] == f"/projects/{projects[0]['id']}"
