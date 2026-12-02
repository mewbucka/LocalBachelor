"""ChatAttachmentRepository: owner-scoped direct chat document attachments (architecture §11)."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import ChatAttachment, Conversation, Message, Project
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

MAX_FILENAME_LEN = 255


class ChatAttachmentRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`ChatAttachment` rows."""

    model = ChatAttachment
    tenant_column = ChatAttachment.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def get(self, attachment_id: int) -> ChatAttachment | None:
        """Fetch one attachment owned by the bound tenant, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(ChatAttachment).where(ChatAttachment.id == attachment_id))
        return self._session.scalar(stmt)

    def list_by_project(self, project_id: int) -> list[ChatAttachment]:
        """List all attachments in caller's project chronologically."""
        self._require_bound()
        stmt = (
            self._scoped(select(ChatAttachment).where(ChatAttachment.project_id == project_id))
            .order_by(ChatAttachment.created_at.asc(), ChatAttachment.id.asc())
        )
        return list(self._session.scalars(stmt))

    def list_by_conversation(self, conversation_id: int) -> list[ChatAttachment]:
        """List all attachments bound to caller's conversation chronologically."""
        self._require_bound()
        stmt = (
            self._scoped(
                select(ChatAttachment).where(ChatAttachment.conversation_id == conversation_id)
            )
            .order_by(ChatAttachment.created_at.asc(), ChatAttachment.id.asc())
        )
        return list(self._session.scalars(stmt))

    def list_active_for_conversation(
        self,
        conversation_id: int,
        compacted_up_to_message_id: int | None = None,
    ) -> list[ChatAttachment]:
        """List sent attachments in ``conversation_id`` not yet covered by compaction."""
        self._require_bound()
        stmt = self._scoped(
            select(ChatAttachment).where(
                ChatAttachment.conversation_id == conversation_id,
                ChatAttachment.message_id.is_not(None),
            )
        )
        if compacted_up_to_message_id is not None:
            stmt = stmt.where(ChatAttachment.message_id > compacted_up_to_message_id)
        stmt = stmt.order_by(
            ChatAttachment.message_id.asc(),
            ChatAttachment.created_at.asc(),
            ChatAttachment.id.asc(),
        )
        return list(self._session.scalars(stmt))

    def list_by_message_ids(self, message_ids: Sequence[int]) -> dict[int, list[ChatAttachment]]:
        """Batch-fetch caller's attachments grouped by ``message_id``."""
        self._require_bound()
        ids = [int(mid) for mid in message_ids]
        if not ids:
            return {}
        stmt = (
            self._scoped(select(ChatAttachment).where(ChatAttachment.message_id.in_(ids)))
            .order_by(ChatAttachment.created_at.asc(), ChatAttachment.id.asc())
        )
        grouped: dict[int, list[ChatAttachment]] = {}
        for att in self._session.scalars(stmt):
            if att.message_id is not None:
                grouped.setdefault(att.message_id, []).append(att)
        return grouped

    def get_unsent_for_project(
        self,
        attachment_ids: Sequence[int],
        *,
        project_id: int,
    ) -> list[ChatAttachment]:
        """Load and validate that every ``attachment_id`` is owned, in ``project_id``, and unsent.

        Raises :class:`LookupError` if any ID is missing, owned by another tenant,
        in a different project, or already bound to a message.
        """
        self._require_bound()
        ordered_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in attachment_ids:
            aid = int(raw_id)
            if aid not in seen:
                seen.add(aid)
                ordered_ids.append(aid)
        if not ordered_ids:
            return []

        stmt = self._scoped(
            select(ChatAttachment).where(
                ChatAttachment.id.in_(ordered_ids),
                ChatAttachment.project_id == project_id,
                ChatAttachment.message_id.is_(None),
            )
        )
        found = {att.id: att for att in self._session.scalars(stmt)}
        if len(found) != len(ordered_ids):
            missing = [aid for aid in ordered_ids if aid not in found]
            raise LookupError(f"Attachments not found or unavailable: {missing}")
        return [found[aid] for aid in ordered_ids]

    def create(
        self,
        *,
        project_id: int,
        filename: str,
        mime_type: str,
        extracted_text: str,
        token_estimate: int,
        conversation_id: int | None = None,
        message_id: int | None = None,
    ) -> ChatAttachment:
        """Persist a new extracted attachment inside caller's project."""
        self._require_bound()
        assert self._owner_id is not None
        project = self._session.scalar(
            select(Project).where(Project.id == project_id, Project.owner_id == self._owner_id)
        )
        if project is None:
            raise LookupError(f"Project {project_id} not found for owner {self._owner_id}")

        if conversation_id is not None:
            conv = self._session.scalar(
                select(Conversation).where(
                    Conversation.id == conversation_id,
                    Conversation.project_id == project_id,
                    Conversation.owner_id == self._owner_id,
                )
            )
            if conv is None:
                raise LookupError(
                    f"Conversation {conversation_id} not found for owner {self._owner_id}"
                )

        if message_id is not None:
            msg = self._session.scalar(
                select(Message).where(
                    Message.id == message_id,
                    Message.owner_id == self._owner_id,
                )
            )
            if msg is None:
                raise LookupError(f"Message {message_id} not found for owner {self._owner_id}")

        cleaned_name = filename.strip()[:MAX_FILENAME_LEN]
        if not cleaned_name:
            raise ValueError("Attachment filename cannot be empty")
        if not extracted_text.strip():
            raise ValueError("Attachment extracted_text cannot be empty")

        att = ChatAttachment(
            owner_id=self._owner_id,
            project_id=project_id,
            conversation_id=conversation_id,
            message_id=message_id,
            filename=cleaned_name,
            mime_type=(mime_type or "application/octet-stream").strip()[:128],
            extracted_text=extracted_text,
            token_estimate=max(0, int(token_estimate)),
            created_at=utc_now_iso(),
        )
        self._session.add(att)
        self._session.flush()
        return att

    def bind_to_message(
        self,
        attachment_ids: Sequence[int],
        *,
        project_id: int,
        conversation_id: int,
        message_id: int,
    ) -> list[ChatAttachment]:
        """Bind caller's unsent project attachments to ``(conversation_id, message_id)``."""
        self._require_bound()
        assert self._owner_id is not None
        if not attachment_ids:
            return []

        conv = self._session.scalar(
            select(Conversation).where(
                Conversation.id == conversation_id,
                Conversation.project_id == project_id,
                Conversation.owner_id == self._owner_id,
            )
        )
        if conv is None:
            raise LookupError(
                f"Conversation {conversation_id} not found for owner {self._owner_id}"
            )

        msg = self._session.scalar(
            select(Message).where(
                Message.id == message_id,
                Message.conversation_id == conversation_id,
                Message.owner_id == self._owner_id,
            )
        )
        if msg is None:
            raise LookupError(f"Message {message_id} not found for owner {self._owner_id}")

        attachments = self.get_unsent_for_project(attachment_ids, project_id=project_id)
        for att in attachments:
            att.conversation_id = conversation_id
            att.message_id = message_id
        self._session.flush()
        return attachments

    def delete(self, attachment_id: int) -> bool:
        """Delete an attachment owned by the bound tenant."""
        self._require_bound()
        att = self.get(attachment_id)
        if att is None:
            return False
        self._session.delete(att)
        self._session.flush()
        return True
