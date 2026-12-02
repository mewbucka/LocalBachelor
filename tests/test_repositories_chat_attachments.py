"""Tenant-isolation A!=B negative suite for ChatAttachmentRepository (architecture §11)."""

from __future__ import annotations

import pytest

from app.repositories.base import TenantScopeError
from app.repositories.chat_attachments import ChatAttachmentRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository


def _seed_two_tenants(db_session):
    users = UserRepository(db_session, None)
    alice = users.create("alice", "alice-pass-1")
    bob = users.create("bob", "bob-pass-1")
    p_alice = ProjectRepository(db_session, alice.id).create("Alice Project")
    p_bob = ProjectRepository(db_session, bob.id).create("Bob Project")
    c_alice = ConversationRepository(db_session, alice.id).create(p_alice.id, "Alice Chat")
    c_bob = ConversationRepository(db_session, bob.id).create(p_bob.id, "Bob Chat")
    m_alice = MessageRepository(db_session, alice.id).create(
        conversation_id=c_alice.id, role="user", content="Hello", mode="assisted"
    )
    m_bob = MessageRepository(db_session, bob.id).create(
        conversation_id=c_bob.id, role="user", content="Hi", mode="assisted"
    )
    db_session.commit()
    return alice, bob, p_alice, p_bob, c_alice, c_bob, m_alice, m_bob


def test_unbound_chat_attachment_repository_refuses_operations(db_session):
    repo = ChatAttachmentRepository(db_session, None)
    with pytest.raises(TenantScopeError):
        repo.get(1)
    with pytest.raises(TenantScopeError):
        repo.list_by_project(1)
    with pytest.raises(TenantScopeError):
        repo.list_by_conversation(1)
    with pytest.raises(TenantScopeError):
        repo.delete(1)


def test_chat_attachment_tenant_isolation_a_not_b(db_session):
    alice, bob, p_alice, p_bob, c_alice, c_bob, m_alice, m_bob = _seed_two_tenants(db_session)

    repo_a = ChatAttachmentRepository(db_session, alice.id)
    repo_b = ChatAttachmentRepository(db_session, bob.id)

    att_a = repo_a.create(
        project_id=p_alice.id,
        filename="secret_thesis.txt",
        mime_type="text/plain",
        extracted_text="Confidential Alice research findings.",
        token_estimate=20,
    )
    db_session.commit()

    # Bob cannot read, list, validate, bind, or delete Alice's attachment.
    assert repo_b.get(att_a.id) is None
    assert repo_b.list_by_project(p_alice.id) == []
    assert repo_b.list_by_conversation(c_alice.id) == []
    assert repo_b.delete(att_a.id) is False
    with pytest.raises(LookupError):
        repo_b.get_unsent_for_project([att_a.id], project_id=p_alice.id)
    with pytest.raises(LookupError):
        repo_b.bind_to_message(
            [att_a.id],
            project_id=p_bob.id,
            conversation_id=c_bob.id,
            message_id=m_bob.id,
        )
    with pytest.raises(LookupError):
        repo_b.create(
            project_id=p_alice.id,
            filename="intruder.txt",
            mime_type="text/plain",
            extracted_text="nope",
            token_estimate=2,
        )

    # Alice binds her attachment to her own conversation & message.
    bound = repo_a.bind_to_message(
        [att_a.id],
        project_id=p_alice.id,
        conversation_id=c_alice.id,
        message_id=m_alice.id,
    )
    db_session.commit()
    assert len(bound) == 1
    assert bound[0].conversation_id == c_alice.id
    assert bound[0].message_id == m_alice.id

    # Still invisible to Bob after binding.
    assert repo_b.list_by_conversation(c_alice.id) == []
    assert repo_b.list_active_for_conversation(c_alice.id) == []
    assert repo_b.list_by_message_ids([m_alice.id]) == {}

    # Active filtering respects compacted_up_to_message_id.
    assert [a.id for a in repo_a.list_active_for_conversation(c_alice.id, None)] == [att_a.id]
    assert repo_a.list_active_for_conversation(c_alice.id, m_alice.id) == []
