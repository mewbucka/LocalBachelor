"""ConversationRepository: owner-scoped conversations CRUD (architecture §3, §11; roadmap 5.2)."""

from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Conversation, Project
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

MAX_CONVERSATION_TITLE_LEN = 200
_WHITESPACE_RE = re.compile(r"\s+")


def auto_title_from_message(message: str, *, max_len: int = 72) -> str:
    """Derive a concise conversation title from the first user message (Open Decision #4)."""
    collapsed = _WHITESPACE_RE.sub(" ", message.strip())
    if not collapsed:
        return "New conversation"
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len - 1].rsplit(" ", 1)[0].strip()
    if len(cut) < 16:
        cut = collapsed[: max_len - 1].strip()
    return f"{cut}…"


class ConversationRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Conversation` rows."""

    model = Conversation
    tenant_column = Conversation.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list_by_project(self, project_id: int) -> list[Conversation]:
        """List caller's conversations inside ``project_id``, newest first."""
        self._require_bound()
        stmt = (
            self._scoped(select(Conversation).where(Conversation.project_id == project_id))
            .order_by(Conversation.created_at.desc(), Conversation.id.desc())
        )
        return list(self._session.scalars(stmt))

    def get(self, conversation_id: int) -> Conversation | None:
        """Fetch one conversation owned by the bound tenant, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Conversation).where(Conversation.id == conversation_id))
        return self._session.scalar(stmt)

    def create(self, project_id: int, title: str) -> Conversation:
        """Create a conversation inside caller's ``project_id``."""
        self._require_bound()
        assert self._owner_id is not None
        project = self._session.scalar(
            select(Project).where(Project.id == project_id, Project.owner_id == self._owner_id)
        )
        if project is None:
            raise LookupError(f"Project {project_id} not found for owner {self._owner_id}")
        cleaned = title.strip()
        if not cleaned or len(cleaned) > MAX_CONVERSATION_TITLE_LEN:
            raise ValueError("Conversation title must be 1..200 characters")
        conv = Conversation(
            owner_id=self._owner_id,
            project_id=project_id,
            title=cleaned,
            created_at=utc_now_iso(),
        )
        self._session.add(conv)
        self._session.flush()
        return conv

    def rename(self, conversation_id: int, title: str) -> Conversation | None:
        """Rename a conversation owned by the bound tenant."""
        self._require_bound()
        cleaned = title.strip()
        if not cleaned or len(cleaned) > MAX_CONVERSATION_TITLE_LEN:
            raise ValueError("Conversation title must be 1..200 characters")
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv.title = cleaned
        self._session.flush()
        return conv

    def set_compaction(
        self,
        conversation_id: int,
        summary: str,
        compacted_up_to_message_id: int,
    ) -> Conversation | None:
        """Persist non-destructive compaction summary and boundary for caller's conversation."""
        self._require_bound()
        conv = self.get(conversation_id)
        if conv is None:
            return None
        conv.compaction_summary = summary.strip()
        conv.compacted_up_to_message_id = compacted_up_to_message_id
        self._session.flush()
        return conv

    def delete(self, conversation_id: int) -> bool:
        """Delete a conversation owned by the bound tenant (cascades messages)."""
        self._require_bound()
        conv = self.get(conversation_id)
        if conv is None:
            return False
        self._session.delete(conv)
        self._session.flush()
        return True
