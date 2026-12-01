"""NoteRepository: owner-scoped research notes CRUD (architecture §3, §11; roadmap 5.2, 5.5)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Message, Note, Project
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

MAX_NOTE_TITLE_LEN = 200


class NoteRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Note` rows."""

    model = Note
    tenant_column = Note.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list_all(self) -> list[Note]:
        """List all notes owned by the bound tenant, newest first."""
        self._require_bound()
        stmt = self._scoped(select(Note)).order_by(Note.created_at.desc(), Note.id.desc())
        return list(self._session.scalars(stmt))

    def list_by_project(self, project_id: int) -> list[Note]:
        """List caller's notes inside ``project_id``, newest first."""
        self._require_bound()
        stmt = (
            self._scoped(select(Note).where(Note.project_id == project_id))
            .order_by(Note.created_at.desc(), Note.id.desc())
        )
        return list(self._session.scalars(stmt))

    def get(self, note_id: int) -> Note | None:
        """Fetch one note owned by the bound tenant, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Note).where(Note.id == note_id))
        return self._session.scalar(stmt)

    def create(
        self,
        *,
        project_id: int,
        title: str,
        content: str,
        message_id: int | None = None,
    ) -> Note:
        """Create a note inside caller's project (verifying project & optional message owner)."""
        self._require_bound()
        assert self._owner_id is not None
        project = self._session.scalar(
            select(Project).where(Project.id == project_id, Project.owner_id == self._owner_id)
        )
        if project is None:
            raise LookupError(f"Project {project_id} not found for owner {self._owner_id}")

        if message_id is not None:
            msg = self._session.scalar(
                select(Message).where(Message.id == message_id, Message.owner_id == self._owner_id)
            )
            if msg is None:
                raise LookupError(f"Message {message_id} not found for owner {self._owner_id}")

        cleaned_title = title.strip()
        cleaned_content = content.strip()
        if not cleaned_title or len(cleaned_title) > MAX_NOTE_TITLE_LEN:
            raise ValueError("Note title must be 1..200 characters")
        if not cleaned_content:
            raise ValueError("Note content cannot be empty")

        note = Note(
            owner_id=self._owner_id,
            project_id=project_id,
            message_id=message_id,
            title=cleaned_title,
            content=cleaned_content,
            created_at=utc_now_iso(),
        )
        self._session.add(note)
        self._session.flush()
        return note

    def update(
        self,
        note_id: int,
        *,
        title: str | None = None,
        content: str | None = None,
    ) -> Note | None:
        """Update title and/or content of a note owned by the bound tenant."""
        self._require_bound()
        note = self.get(note_id)
        if note is None:
            return None
        if title is not None:
            cleaned_title = title.strip()
            if not cleaned_title or len(cleaned_title) > MAX_NOTE_TITLE_LEN:
                raise ValueError("Note title must be 1..200 characters")
            note.title = cleaned_title
        if content is not None:
            cleaned_content = content.strip()
            if not cleaned_content:
                raise ValueError("Note content cannot be empty")
            note.content = cleaned_content
        self._session.flush()
        return note

    def delete(self, note_id: int) -> bool:
        """Delete a note owned by the bound tenant."""
        self._require_bound()
        note = self.get(note_id)
        if note is None:
            return False
        self._session.delete(note)
        self._session.flush()
        return True
