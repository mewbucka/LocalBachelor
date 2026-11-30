"""Tenant-isolation tests for JobRepository (architecture §10, §11; task 3.5).

Mandatory A≠B negative suite: user A (and admin) cannot list, get, or cancel
any job owned by user B; unbound repository instances refuse tenant operations.
"""

from __future__ import annotations

import pytest

from app.repositories.base import TenantScopeError
from app.repositories.jobs import JobRepository
from app.repositories.users import UserRepository


@pytest.fixture()
def seed(db_session):
    repo = UserRepository(db_session, None)
    admin = repo.create("admin1", "admin-pass", role="admin")
    alice = repo.create("alice", "alice-pass", role="user")
    bob = repo.create("bob", "bob-pass", role="user")
    db_session.commit()
    return {"session": db_session, "admin": admin, "alice": alice, "bob": bob}


def test_unbound_job_repository_refuses_tenant_operations(seed):
    unbound = JobRepository(seed["session"], None)
    with pytest.raises(TenantScopeError):
        unbound.enqueue("source.index", {"source_id": 1})
    with pytest.raises(TenantScopeError):
        unbound.list()
    with pytest.raises(TenantScopeError):
        unbound.get(1)
    with pytest.raises(TenantScopeError):
        unbound.cancel(1)


def test_user_a_cannot_read_or_cancel_user_b_job(seed):
    db = seed["session"]
    alice_repo = JobRepository(db, seed["alice"].id)
    bob_repo = JobRepository(db, seed["bob"].id)
    admin_repo = JobRepository(db, seed["admin"].id)

    alice_job = alice_repo.enqueue("source.index", {"source_id": 1})
    bob_job = bob_repo.enqueue("source.index", {"source_id": 2})
    db.commit()

    # Alice sees only her own job and cannot read or cancel Bob's.
    assert [j.id for j in alice_repo.list()] == [alice_job.id]
    assert alice_repo.get(bob_job.id) is None
    assert alice_repo.cancel(bob_job.id) is None

    # Admin also cannot read or cancel Bob's tenant job.
    assert admin_repo.list() == []
    assert admin_repo.get(bob_job.id) is None
    assert admin_repo.cancel(bob_job.id) is None

    # Bob's job is untouched and still queued.
    bob_check = bob_repo.get(bob_job.id)
    assert bob_check is not None and bob_check.state == "queued"
