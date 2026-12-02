"""Non-destructive conversation context compaction service.

Keeps all historical messages intact in SQLite and visible in the chat UI while
summarizing older turns into ``conversations.compaction_summary`` and recording
the inclusive boundary in ``conversations.compacted_up_to_message_id``.

Never holds an open SQLite transaction while streaming from the chat provider.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import httpx
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import SecretsBox
from app.models import ChatAttachment, Message
from app.providers.chat import ChatMessage, ChatParams, ChatProvider
from app.repositories.chat_attachments import ChatAttachmentRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository, decode_json_field
from app.services.prompts import format_attachments_block

#: Number of most-recent raw messages kept uncompacted (2 full user+assistant turns).
COMPACT_KEEP_RECENT_MESSAGES = 4

#: Universal English compaction system prompt: replies in the conversation's language
#: while preserving all facts, decisions, open questions, and cited [S<n>] source markers.
COMPACTION_SYSTEM_PROMPT = (
    "You are a research conversation compactor. Produce a concise, high-fidelity "
    "rolling summary of the conversation history so future turns retain full context.\n\n"
    "MANDATORY RULES:\n"
    "- Write the summary in the SAME language as the conversation.\n"
    "- Preserve ALL cited source markers (e.g. [S1], [S2], [W1]) and their source titles "
    "verbatim whenever they appear.\n"
    "- Preserve key facts, filenames, numbers, dates, entities, and constraints from any "
    "<attached_document> blocks as well as conversation turns without inventing details.\n\n"
    "Organize the summary into these four concise sections:\n"
    "1. Goal & topic\n"
    "2. Key facts, numbers, entities, and cited sources ([S<n>] markers and source titles)\n"
    "3. Decisions & constraints\n"
    "4. Open questions"
)


class CompactionError(RuntimeError):
    """Raised when compaction cannot run (e.g. insufficient history or empty summary)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CompactionResult:
    """Result of compacting a conversation."""

    conversation_id: int
    compaction_summary: str
    compacted_up_to_message_id: int
    compacted_message_count: int
    kept_recent_count: int


def filter_uncompacted_messages(
    messages: Sequence[Message],
    compacted_up_to_message_id: int | None,
) -> list[Message]:
    """Return messages chronologically AFTER ``compacted_up_to_message_id``."""
    if compacted_up_to_message_id is None:
        return list(messages)
    return [m for m in messages if m.id > compacted_up_to_message_id]


def select_messages_for_compaction(
    messages: Sequence[Message],
    compacted_up_to_message_id: int | None,
    *,
    keep_recent: int = COMPACT_KEEP_RECENT_MESSAGES,
) -> tuple[list[Message], list[Message]]:
    """Split uncompacted messages into ``(to_compact, kept_recent)``.

    Returns empty ``to_compact`` when there are not enough uncompacted messages
    beyond the ``keep_recent`` raw tail.
    """
    uncompacted = filter_uncompacted_messages(messages, compacted_up_to_message_id)
    if len(uncompacted) <= keep_recent:
        return [], uncompacted
    split_idx = len(uncompacted) - keep_recent
    return uncompacted[:split_idx], uncompacted[split_idx:]


def can_compact_messages(
    messages: Sequence[Message],
    compacted_up_to_message_id: int | None,
    *,
    keep_recent: int = COMPACT_KEEP_RECENT_MESSAGES,
) -> bool:
    """True when there is at least one older message eligible for compaction."""
    to_compact, _ = select_messages_for_compaction(
        messages, compacted_up_to_message_id, keep_recent=keep_recent
    )
    return len(to_compact) > 0


def _format_message_for_compaction(
    msg: Message,
    attachments: Sequence[ChatAttachment] = (),
) -> str:
    role_label = "User" if msg.role == "user" else "Assistant"
    lines = [f"{role_label}: {msg.content.strip()}"]
    if attachments:
        att_block = format_attachments_block(
            [(att.filename, att.extracted_text) for att in attachments]
        )
        if att_block:
            lines.append(att_block)
    citations = decode_json_field(msg.citations)
    if isinstance(citations, list):
        source_refs: list[str] = []
        seen: set[tuple[str, str]] = set()
        for item in citations:
            if not isinstance(item, dict) or item.get("status") != "valid":
                continue
            marker = str(item.get("marker") or "").strip()
            title = str(item.get("source_title") or "").strip()
            if marker and (marker, title) not in seen:
                seen.add((marker, title))
                source_refs.append(f"[{marker}] {title}" if title else f"[{marker}]")
        if source_refs:
            lines.append(f"  Cited sources: {'; '.join(source_refs)}")
    return "\n".join(lines)


def build_compaction_messages(
    existing_summary: str | None,
    messages_to_compact: Sequence[Message],
    *,
    attachments_by_message: Mapping[int, Sequence[ChatAttachment]] | None = None,
) -> list[ChatMessage]:
    """Compose the prompt sent to the chat provider to summarize older turns."""
    sections: list[str] = []
    if existing_summary and existing_summary.strip():
        sections.append(f"Existing summary of earlier turns:\n{existing_summary.strip()}")
    att_map = attachments_by_message or {}
    formatted_turns = "\n\n".join(
        _format_message_for_compaction(m, att_map.get(m.id, ())) for m in messages_to_compact
    )
    sections.append(f"Conversation turns to incorporate into the summary:\n{formatted_turns}")
    sections.append("Produce the updated consolidated summary now.")
    return [
        ChatMessage(role="system", content=COMPACTION_SYSTEM_PROMPT),
        ChatMessage(role="user", content="\n\n".join(sections)),
    ]


async def compact_conversation(
    *,
    session_factory: sessionmaker[Session],
    owner_id: int,
    conversation_id: int,
    secrets: SecretsBox,
    chat_provider: ChatProvider | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    keep_recent: int = COMPACT_KEEP_RECENT_MESSAGES,
) -> CompactionResult:
    """Summarize older turns of ``conversation_id`` non-destructively.

    Closes the DB session before calling the chat provider over HTTP, then opens
    a short transaction to persist ``compaction_summary`` and
    ``compacted_up_to_message_id``.
    """
    from app.services.chat import resolve_user_chat_provider, split_think_tags

    # Stage 1: short read transaction.
    session = session_factory()
    try:
        conv = ConversationRepository(session, owner_id).get(conversation_id)
        if conv is None:
            raise LookupError(f"Conversation {conversation_id} not found")
        all_messages = MessageRepository(session, owner_id).list_by_conversation(conv.id)
        to_compact, kept_recent = select_messages_for_compaction(
            all_messages, conv.compacted_up_to_message_id, keep_recent=keep_recent
        )
        if not to_compact:
            raise CompactionError(
                "not_enough_history",
                "Not enough conversation history to compact",
            )
        existing_summary = conv.compaction_summary
        new_boundary_id = to_compact[-1].id
        attachments_by_message = ChatAttachmentRepository(session, owner_id).list_by_message_ids(
            [m.id for m in to_compact]
        )
        provider = chat_provider or resolve_user_chat_provider(
            session, owner_id, secrets, transport=transport
        )
        prompt_messages = build_compaction_messages(
            existing_summary,
            to_compact,
            attachments_by_message=attachments_by_message,
        )
    finally:
        session.close()

    # Stage 2: HTTP call to chat provider (ZERO open SQLite sessions).
    parts: list[str] = []
    async for ev in provider.stream(
        prompt_messages,
        ChatParams(temperature=0.1),
    ):
        if ev.type == "token" and ev.delta:
            parts.append(ev.delta)

    raw_summary = "".join(parts)
    _, cleaned_summary = split_think_tags(raw_summary)
    summary_text = cleaned_summary.strip()
    if not summary_text:
        raise CompactionError("empty_summary", "Compaction returned an empty summary")

    # Stage 3: short write transaction.
    session = session_factory()
    try:
        updated = ConversationRepository(session, owner_id).set_compaction(
            conversation_id,
            summary_text,
            new_boundary_id,
        )
        if updated is None:
            raise LookupError(f"Conversation {conversation_id} not found")
        session.commit()
    finally:
        session.close()

    return CompactionResult(
        conversation_id=conversation_id,
        compaction_summary=summary_text,
        compacted_up_to_message_id=new_boundary_id,
        compacted_message_count=len(to_compact),
        kept_recent_count=len(kept_recent),
    )
