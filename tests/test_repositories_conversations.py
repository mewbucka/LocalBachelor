"""A≠B negative tenant-isolation suite for ConversationRepository (architecture §11; 5.2)."""

from __future__ import annotations

import pytest

from app.repositories.conversations import ConversationRepository, auto_title_from_message
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository


def test_auto_title_from_message():
    assert auto_title_from_message("   ") == "New conversation"
    assert auto_title_from_message("Short   question\nhere") == "Short question here"
    long_msg = (
        "Explain the Carpathian brown bear population trends and camera trap methods in detail"
    )
    titled = auto_title_from_message(long_msg, max_len=40)
    assert len(titled) <= 40
    assert titled.endswith("…")


def test_conversation_repository_a_cannot_access_b(db_session):
    u_repo = UserRepository(db_session, None)
    alice = u_repo.create("alice", "alice-pass-1", role="admin")
    bob = u_repo.create("bob", "bob-pass-1", role="user")
    p_alice = ProjectRepository(db_session, alice.id).create("Alice P")
    p_bob = ProjectRepository(db_session, bob.id).create("Bob P")

    c_bob = ConversationRepository(db_session, bob.id).create(p_bob.id, "Bob secret thread")
    c_alice = ConversationRepository(db_session, alice.id).create(p_alice.id, "Alice thread")
    db_session.commit()

    # Even though alice is an admin, she cannot read, list, create in, rename, or delete Bob's data.
    alice_repo = ConversationRepository(db_session, alice.id)
    assert alice_repo.get(c_bob.id) is None
    assert alice_repo.list_by_project(p_bob.id) == []
    assert [c.id for c in alice_repo.list_by_project(p_alice.id)] == [c_alice.id]
    assert alice_repo.rename(c_bob.id, "Hacked") is None
    assert alice_repo.delete(c_bob.id) is False
    with pytest.raises(LookupError):
        alice_repo.create(p_bob.id, "Injected")

    # Bob's conversation remains untouched.
    bob_repo = ConversationRepository(db_session, bob.id)
    reloaded = bob_repo.get(c_bob.id)
    assert reloaded is not None and reloaded.title == "Bob secret thread"
