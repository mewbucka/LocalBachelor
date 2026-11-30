"""Tenant-isolation tests for ChunkRepository (architecture §7, §11; task 3.8).

Mandatory A≠B negative suite: user A (and admin) cannot list, read, or count
any chunks owned by user B; active-version reads never leak building/abandoned
versions.
"""

from __future__ import annotations

import pytest

from app.models import Chunk
from app.repositories.base import TenantScopeError
from app.repositories.chunks import ChunkRepository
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
    s_alice = SourceRepository(db_session, alice.id).create(
        project_id=p_alice.id,
        kind="file",
        title="a.txt",
        file_sha256="a" * 64,
        content_sha256="a" * 64,
    )
    s_bob = SourceRepository(db_session, bob.id).create(
        project_id=p_bob.id,
        kind="file",
        title="b.txt",
        file_sha256="b" * 64,
        content_sha256="b" * 64,
    )
    s_alice.active_index_version = 1
    s_bob.active_index_version = 1
    db_session.flush()

    c_alice_v1 = Chunk(
        source_id=s_alice.id,
        owner_id=alice.id,
        parent_id=None,
        index_version=1,
        file_sha256="a" * 64,
        parser_version="txt-1",
        chunk_config_version=1,
        embedding_model_id="m",
        embedding_dim=4,
        lang="en",
        page=1,
        char_start=0,
        char_end=10,
        token_count=5,
        heading_path="",
        text="Alice v1",
    )
    c_alice_v2 = Chunk(
        source_id=s_alice.id,
        owner_id=alice.id,
        parent_id=None,
        index_version=2,
        file_sha256="a" * 64,
        parser_version="txt-1",
        chunk_config_version=1,
        embedding_model_id="m",
        embedding_dim=4,
        lang="en",
        page=1,
        char_start=0,
        char_end=10,
        token_count=5,
        heading_path="",
        text="Alice v2 building",
    )
    c_bob_v1 = Chunk(
        source_id=s_bob.id,
        owner_id=bob.id,
        parent_id=None,
        index_version=1,
        file_sha256="b" * 64,
        parser_version="txt-1",
        chunk_config_version=1,
        embedding_model_id="m",
        embedding_dim=4,
        lang="en",
        page=1,
        char_start=0,
        char_end=10,
        token_count=5,
        heading_path="",
        text="Bob secret v1",
    )
    db_session.add_all([c_alice_v1, c_alice_v2, c_bob_v1])
    db_session.commit()
    return {
        "session": db_session,
        "admin": admin,
        "alice": alice,
        "bob": bob,
        "s_alice": s_alice,
        "s_bob": s_bob,
        "c_alice_v1": c_alice_v1,
        "c_alice_v2": c_alice_v2,
        "c_bob_v1": c_bob_v1,
    }


def test_unbound_chunk_repository_refuses_operations(seed):
    unbound = ChunkRepository(seed["session"], None)
    with pytest.raises(TenantScopeError):
        unbound.list_active_for_source(seed["s_alice"])
    with pytest.raises(TenantScopeError):
        unbound.get_for_source(seed["s_alice"], seed["c_alice_v1"].id)
    with pytest.raises(TenantScopeError):
        unbound.get_by_id(seed["c_alice_v1"].id)
    with pytest.raises(TenantScopeError):
        unbound.count_active_by_sources([seed["s_alice"]])


def test_user_a_and_admin_cannot_read_user_b_chunks_and_active_version_is_enforced(seed):
    db = seed["session"]
    alice_repo = ChunkRepository(db, seed["alice"].id)
    admin_repo = ChunkRepository(db, seed["admin"].id)

    # Alice sees ONLY her active version (v1), NEVER v2 building, NEVER Bob's chunks.
    active = alice_repo.list_active_for_source(seed["s_alice"])
    assert [c.id for c in active] == [seed["c_alice_v1"].id]
    assert alice_repo.get_for_source(seed["s_alice"], seed["c_alice_v2"].id) is None

    # A≠B: Alice cannot access Bob's chunks via any method.
    assert alice_repo.list_active_for_source(seed["s_bob"]) == []
    assert alice_repo.get_for_source(seed["s_bob"], seed["c_bob_v1"].id) is None
    assert alice_repo.get_by_id(seed["c_bob_v1"].id) is None
    assert alice_repo.count_active_by_sources([seed["s_bob"]]) == {seed["s_bob"].id: 0}

    # Admin cannot read Bob's tenant chunks either.
    assert admin_repo.list_active_for_source(seed["s_bob"]) == []
    assert admin_repo.get_for_source(seed["s_bob"], seed["c_bob_v1"].id) is None
    assert admin_repo.get_by_id(seed["c_bob_v1"].id) is None
