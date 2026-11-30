"""Tenant-isolation tests for ProjectRepository (architecture §11, task 3.2).

Mandatory A≠B negative suite: user A cannot read, rename, or delete any
project owned by user B — and neither can an admin (no admin bypass on
tenant data).
"""

from __future__ import annotations

import pytest

from app.repositories.base import TenantScopeError
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository


@pytest.fixture()
def seed(db_session):
    repo = UserRepository(db_session, None)
    admin = repo.create("admin1", "admin-pass", role="admin")
    alice = repo.create("alice", "alice-pass", role="user")
    bob = repo.create("bob", "bob-pass", role="user")
    db_session.commit()
    return {"session": db_session, "admin": admin, "alice": alice, "bob": bob}


def test_unbound_repository_refuses_all_operations(seed):
    unbound = ProjectRepository(seed["session"], None)
    with pytest.raises(TenantScopeError):
        unbound.list()
    with pytest.raises(TenantScopeError):
        unbound.get(1)
    with pytest.raises(TenantScopeError):
        unbound.create("Nope")
    with pytest.raises(TenantScopeError):
        unbound.rename(1, "Nope")
    with pytest.raises(TenantScopeError):
        unbound.delete(1)


def test_owner_crud_happy_path(seed):
    db = seed["session"]
    alice_repo = ProjectRepository(db, seed["alice"].id)

    created = alice_repo.create("  Carpathian Bears  ")
    assert created.name == "Carpathian Bears"
    assert created.owner_id == seed["alice"].id

    listed = alice_repo.list()
    assert [p.id for p in listed] == [created.id]

    fetched = alice_repo.get(created.id)
    assert fetched is not None and fetched.id == created.id

    renamed = alice_repo.rename(created.id, "Bears 2025")
    assert renamed is not None and renamed.name == "Bears 2025"

    assert alice_repo.delete(created.id) is True
    assert alice_repo.get(created.id) is None
    assert alice_repo.delete(created.id) is False


def test_name_validation_rejects_blank_or_too_long(seed):
    repo = ProjectRepository(seed["session"], seed["alice"].id)
    with pytest.raises(ValueError):
        repo.create("   ")
    with pytest.raises(ValueError):
        repo.create("x" * 201)


def test_user_a_cannot_read_rename_or_delete_user_b_project(seed):
    db = seed["session"]
    alice_repo = ProjectRepository(db, seed["alice"].id)
    bob_repo = ProjectRepository(db, seed["bob"].id)
    admin_repo = ProjectRepository(db, seed["admin"].id)

    bob_proj = bob_repo.create("Bob Secret Thesis")
    alice_proj = alice_repo.create("Alice Thesis")
    db.commit()

    # Alice cannot list, get, rename, or delete Bob's project.
    assert [p.id for p in alice_repo.list()] == [alice_proj.id]
    assert alice_repo.get(bob_proj.id) is None
    assert alice_repo.rename(bob_proj.id, "Hijacked") is None
    assert alice_repo.delete(bob_proj.id) is False

    # Even an admin cannot read, rename, or delete Bob's tenant project.
    assert admin_repo.list() == []
    assert admin_repo.get(bob_proj.id) is None
    assert admin_repo.rename(bob_proj.id, "Admin Hijack") is None
    assert admin_repo.delete(bob_proj.id) is False

    # Bob's project remains completely intact.
    still_there = bob_repo.get(bob_proj.id)
    assert still_there is not None and still_there.name == "Bob Secret Thesis"
