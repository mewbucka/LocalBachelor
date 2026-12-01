"""A≠B negative tenant-isolation suite for NoteRepository (architecture §11; roadmap 5.5)."""

from __future__ import annotations

import pytest

from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.notes import NoteRepository
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository


def test_note_repository_a_cannot_access_b(db_session):
    u_repo = UserRepository(db_session, None)
    alice = u_repo.create("alice", "alice-pass-1", role="admin")
    bob = u_repo.create("bob", "bob-pass-1", role="user")

    p_alice = ProjectRepository(db_session, alice.id).create("Alice P")
    p_bob = ProjectRepository(db_session, bob.id).create("Bob P")
    c_bob = ConversationRepository(db_session, bob.id).create(p_bob.id, "Bob Conv")
    m_bob = MessageRepository(db_session, bob.id).create(
        conversation_id=c_bob.id, role="assistant", content="Bob answer [S1]", mode="sources_only"
    )

    n_bob = NoteRepository(db_session, bob.id).create(
        project_id=p_bob.id,
        title="Bob Secret Note",
        content="Private findings",
        message_id=m_bob.id,
    )
    n_alice = NoteRepository(db_session, alice.id).create(
        project_id=p_alice.id, title="Alice Note", content="Own note"
    )
    db_session.commit()

    # Even though Alice is admin, she cannot read, list, create in B's project,
    # link B's message, update, or delete B's notes.
    alice_notes = NoteRepository(db_session, alice.id)
    assert alice_notes.get(n_bob.id) is None
    assert alice_notes.list_by_project(p_bob.id) == []
    assert [n.id for n in alice_notes.list_all()] == [n_alice.id]
    assert alice_notes.update(n_bob.id, title="Tampered") is None
    assert alice_notes.delete(n_bob.id) is False

    with pytest.raises(LookupError):
        alice_notes.create(project_id=p_bob.id, title="Injected", content="Nope")
    with pytest.raises(LookupError):
        alice_notes.create(
            project_id=p_alice.id, title="Cross-msg", content="Nope", message_id=m_bob.id
        )

    # Bob's note stays completely intact.
    reloaded = NoteRepository(db_session, bob.id).get(n_bob.id)
    assert reloaded is not None and reloaded.title == "Bob Secret Note"
