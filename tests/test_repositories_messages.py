"""A≠B negative tenant-isolation suite for MessageRepository (architecture §11; 5.2)."""

from __future__ import annotations

import pytest

from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository


def test_message_repository_a_cannot_access_b(db_session):
    u_repo = UserRepository(db_session, None)
    alice = u_repo.create("alice", "alice-pass-1", role="admin")
    bob = u_repo.create("bob", "bob-pass-1", role="user")
    p_bob = ProjectRepository(db_session, bob.id).create("Bob P")
    c_bob = ConversationRepository(db_session, bob.id).create(p_bob.id, "Bob Thread")

    bob_msgs = MessageRepository(db_session, bob.id)
    m_bob = bob_msgs.create(
        conversation_id=c_bob.id,
        role="user",
        content="Bob private question",
        mode="sources_only",
    )
    db_session.commit()

    alice_msgs = MessageRepository(db_session, alice.id)
    assert alice_msgs.get(m_bob.id) is None
    assert alice_msgs.list_by_conversation(c_bob.id) == []
    assert alice_msgs.delete(m_bob.id) is False
    with pytest.raises(LookupError):
        alice_msgs.create(
            conversation_id=c_bob.id,
            role="user",
            content="Injected",
            mode="assisted",
        )

    assert bob_msgs.get(m_bob.id) is not None
