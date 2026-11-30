"""Tenant-isolation tests for SourceRepository (architecture §11; task 3.6).

Mandatory A≠B negative suite: user A (and admin) cannot list, read, create into,
update, or delete any source owned by user B.
"""

from __future__ import annotations

import pytest

from app.repositories.base import TenantScopeError
from app.repositories.projects import ProjectRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository


@pytest.fixture()
def seed(db_session):
    users = UserRepository(db_session, None)
    admin = users.create("admin1", "admin-pass", role="admin")
    alice = users.create("alice", "alice-pass", role="user")
    bob = users.create("bob", "bob-pass", role="user")
    db_session.flush()
    p_alice = ProjectRepository(db_session, alice.id).create("Alice Proj")
    p_bob = ProjectRepository(db_session, bob.id).create("Bob Proj")
    db_session.commit()
    return {
        "session": db_session,
        "admin": admin,
        "alice": alice,
        "bob": bob,
        "p_alice": p_alice,
        "p_bob": p_bob,
    }


def test_unbound_source_repository_refuses_operations(seed):
    unbound = SourceRepository(seed["session"], None)
    with pytest.raises(TenantScopeError):
        unbound.list_by_project(seed["p_alice"].id)
    with pytest.raises(TenantScopeError):
        unbound.get(1)
    with pytest.raises(TenantScopeError):
        unbound.create(project_id=seed["p_alice"].id, kind="file", title="x.txt")
    with pytest.raises(TenantScopeError):
        unbound.update_status(1, "ready")
    with pytest.raises(TenantScopeError):
        unbound.delete(1)


def test_user_a_cannot_read_create_update_or_delete_user_b_source(seed):
    db = seed["session"]
    alice_repo = SourceRepository(db, seed["alice"].id)
    bob_repo = SourceRepository(db, seed["bob"].id)
    admin_repo = SourceRepository(db, seed["admin"].id)

    bob_src = bob_repo.create(
        project_id=seed["p_bob"].id,
        kind="file",
        title="bob-secret.pdf",
        file_sha256="b" * 64,
        content_sha256="b" * 64,
    )
    alice_src = alice_repo.create(
        project_id=seed["p_alice"].id,
        kind="file",
        title="alice.pdf",
        file_sha256="a" * 64,
        content_sha256="a" * 64,
    )
    db.commit()

    # Alice cannot list Bob's project sources, get/update/delete Bob's source,
    # or create a source inside Bob's project.
    assert alice_repo.list_by_project(seed["p_bob"].id) == []
    assert [s.id for s in alice_repo.list_by_project(seed["p_alice"].id)] == [alice_src.id]
    assert alice_repo.get(bob_src.id) is None
    assert alice_repo.update_status(bob_src.id, "failed") is None
    assert alice_repo.delete(bob_src.id) is False
    with pytest.raises(LookupError):
        alice_repo.create(project_id=seed["p_bob"].id, kind="file", title="inject.txt")

    # Admin also cannot touch Bob's sources.
    assert admin_repo.list_by_project(seed["p_bob"].id) == []
    assert admin_repo.get(bob_src.id) is None
    assert admin_repo.delete(bob_src.id) is False

    # Bob's source remains intact.
    still = bob_repo.get(bob_src.id)
    assert still is not None and still.title == "bob-secret.pdf"
