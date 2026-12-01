"""MessageRepository: owner-scoped chat message persistence (architecture §3, §11; roadmap 5.2)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Conversation, Message
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

VALID_MESSAGE_ROLES: frozenset[str] = frozenset({"user", "assistant"})


def decode_json_field(raw: str | None) -> Any:
    """Decode a stored JSON column (citations / provenance), returning ``None`` if absent."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


class MessageRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Message` rows."""

    model = Message
    tenant_column = Message.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list_by_conversation(self, conversation_id: int) -> list[Message]:
        """List messages in caller's conversation in chronological order."""
        self._require_bound()
        stmt = (
            self._scoped(select(Message).where(Message.conversation_id == conversation_id))
            .order_by(Message.created_at.asc(), Message.id.asc())
        )
        return list(self._session.scalars(stmt))

    def get(self, message_id: int) -> Message | None:
        """Fetch one message owned by the bound tenant, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Message).where(Message.id == message_id))
        return self._session.scalar(stmt)

    def create(
        self,
        *,
        conversation_id: int,
        role: str,
        content: str,
        mode: str,
        citations: Sequence[Mapping[str, Any]] | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> Message:
        """Persist one message after verifying ``conversation_id`` belongs to the bound owner."""
        self._require_bound()
        assert self._owner_id is not None
        if role not in VALID_MESSAGE_ROLES:
            raise ValueError(f"Invalid message role: {role!r}")
        conv = self._session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.owner_id == self._owner_id,
            )
        )
        if conv is None:
            raise LookupError(
                f"Conversation {conversation_id} not found for owner {self._owner_id}"
            )
        msg = Message(
            conversation_id=conversation_id,
            owner_id=self._owner_id,
            role=role,
            content=content,
            mode=mode,
            citations=json.dumps(list(citations), ensure_ascii=False)
            if citations is not None
            else None,
            provenance=json.dumps(dict(provenance), ensure_ascii=False)
            if provenance is not None
            else None,
            created_at=utc_now_iso(),
        )
        self._session.add(msg)
        self._session.flush()
        return msg

    def delete(self, message_id: int) -> bool:
        """Delete one message owned by the bound tenant."""
        self._require_bound()
        msg = self.get(message_id)
        if msg is None:
            return False
        self._session.delete(msg)
        self._session.flush()
        return True
