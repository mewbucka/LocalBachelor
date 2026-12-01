"""Grounded & assisted chat pipeline with SSE streaming and provenance v1 (roadmap 5.2, 5.3).

Pipeline stages:
1. Validate request & mode (``sources_only`` | ``assisted`` | ``web``).
2. Resolve user settings (chat provider, embedding provider, ``top_k``,
   ``prompt_context_budget``, system prompt template).
3. Load or create owner-scoped ``Conversation`` (auto-titled from first user
   message) and persist the ``user`` message row.
4. Retrieve active-version chunks via hybrid retrieval (gracefully skipped in
   ``assisted`` mode when the project has 0 indexed sources or no embeddings).
5. Apply chat-tokenizer context budget truncation (falling back to 2.0 chars/token)
   across retrieved chunks and prior conversation turns.
6. Assign prompt-time ``[S<n>]`` markers, render the English system prompt, and
   close the DB session BEFORE streaming tokens over HTTP.
7. Stream SSE ``token`` events live; after stream completion, validate every
   emitted marker against the request marker→chunk map; emit final SSE
   ``citations`` event; persist assistant message + ``provenance_schema_version: 1``
   ONLY AFTER validation; emit SSE ``done``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import SecretsBox
from app.core.settings_registry import (
    SETTING_SPECS,
    keys_in_section,
    resolve_effective_value,
)
from app.models import Message, Source, User
from app.providers.chat import ChatMessage, ChatParams, ChatProvider, ChatProviderError
from app.providers.embeddings.base import EmbeddingProvider
from app.providers.factory import build_chat_provider
from app.repositories.conversations import ConversationRepository, auto_title_from_message
from app.repositories.messages import MessageRepository
from app.repositories.notes import NoteRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.services.citations import (
    MarkerTarget,
    ValidatedCitation,
    build_marker_map,
    citation_summary,
    summarize_used_sources,
    validate_citations,
)
from app.services.indexer import resolve_user_embedding_provider
from app.services.prompts import (
    VALID_CHAT_MODES,
    format_notes_block,
    format_sources_block,
    render_system_prompt,
    resolve_system_prompt,
)
from app.services.retrieval import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)

PROVENANCE_SCHEMA_VERSION = 1
DEFAULT_CONTEXT_BUDGET = 6000
DEFAULT_TEMPERATURE = 0.2


@dataclass(frozen=True)
class PreparedChatTurn:
    """All prompt-time state prepared before closing the DB session and opening SSE."""

    owner_id: int
    project_id: int
    conversation_id: int
    conversation_title: str
    user_message_id: int
    mode: str
    chat_provider: ChatProvider
    chat_messages: tuple[ChatMessage, ...]
    chat_params: ChatParams
    prompt_template_version: int
    marker_map: dict[str, MarkerTarget]
    retrieved_chunks: tuple[RetrievedChunk, ...]
    index_versions: dict[int, int]


def resolve_user_chat_provider(
    session: Session,
    owner_id: int,
    secrets: SecretsBox,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ChatProvider:
    """Build the effective ``ChatProvider`` for ``owner_id`` (own -> admin -> default)."""
    user = session.get(User, owner_id)
    if user is None or not user.active:
        raise PermissionError(f"User {owner_id} is missing or inactive")

    own_repo = SettingsRepository(session, owner_id, actor=user, secrets=secrets)
    admin_repo = SettingsRepository(session, None, actor=user, secrets=secrets)
    config: dict[str, object] = {}

    for key in keys_in_section("chat"):
        spec = SETTING_SPECS[key]
        if spec.secret:
            own_state = own_repo.secret_state(key)
            if own_state == "stored":
                config[key] = own_repo.get_secret(key) or ""
            elif own_state == "undecryptable":
                config[key] = ""
            else:
                config[key] = admin_repo.get_secret(key) or ""
            continue
        own = own_repo.get(key) if spec.scope == "personal" else None
        val, _ = resolve_effective_value(spec, own, admin_repo.get(key))
        config[key] = val

    return build_chat_provider(config, transport=transport)


def resolve_user_context_budget(session: Session, owner_id: int) -> int:
    """Resolve effective ``prompt_context_budget`` (chat tokens) for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["prompt_context_budget"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("prompt_context_budget"),
        admin_repo.get("prompt_context_budget"),
    )
    return (
        int(val)
        if isinstance(val, int) and not isinstance(val, bool)
        else DEFAULT_CONTEXT_BUDGET
    )


def _truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    token_counter: Callable[[str], int],
) -> str:
    """Trim ``text`` to fit within ``max_tokens`` using binary search over ``token_counter``."""
    if max_tokens <= 0 or not text:
        return ""
    if token_counter(text) <= max_tokens:
        return text
    lo, hi = 1, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if token_counter(text[:mid]) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return text[:best].rstrip()


def fit_chunks_and_history_to_budget(
    *,
    chunks: Sequence[RetrievedChunk],
    history: Sequence[Message],
    user_message: str,
    template_overhead_tokens: int,
    notes_tokens: int,
    budget_tokens: int,
    token_counter: Callable[[str], int],
) -> tuple[list[RetrievedChunk], list[ChatMessage]]:
    """Truncate retrieved chunks and conversation history to fit ``budget_tokens`` (chat tokens).

    Priority order:
    1. System prompt template overhead + current user message + optional notes.
    2. Retrieved source chunks in descending relevance rank (at most ``budget``).
    3. Recent conversation history turns (most recent first) in any remaining budget.
    """
    user_tokens = token_counter(user_message)
    available = max(0, budget_tokens - template_overhead_tokens - user_tokens - notes_tokens)

    # Reserve at most 25% of available space for history when chunks are present,
    # or 100% of available space when there are no retrieved chunks.
    history_reserve = int(available * 0.25) if chunks else available
    chunk_budget = available - history_reserve if chunks else 0

    fitted_chunks: list[RetrievedChunk] = []
    used_chunk_tokens = 0
    for chunk in chunks:
        c_tokens = token_counter(chunk.text) + 20  # small header overhead
        if used_chunk_tokens + c_tokens <= chunk_budget:
            fitted_chunks.append(chunk)
            used_chunk_tokens += c_tokens
        elif not fitted_chunks and chunk_budget > 40:
            # Always preserve a truncated top-1 chunk if a single parent chunk exceeds budget.
            trimmed = _truncate_text_to_tokens(chunk.text, chunk_budget - 20, token_counter)
            if trimmed:
                fitted_chunks.append(replace(chunk, text=trimmed))
                used_chunk_tokens += token_counter(trimmed) + 20
            break
        else:
            break

    remaining_for_history = max(0, available - used_chunk_tokens)
    selected_history: list[ChatMessage] = []
    used_hist = 0
    for msg in reversed(history):
        if msg.role not in ("user", "assistant"):
            continue
        m_tokens = token_counter(msg.content) + 8
        if used_hist + m_tokens > remaining_for_history:
            break
        selected_history.append(
            ChatMessage(role="user" if msg.role == "user" else "assistant", content=msg.content)
        )
        used_hist += m_tokens
    selected_history.reverse()

    return fitted_chunks, selected_history


def build_provenance_v1(
    *,
    chat_model_id: str,
    chat_model_version: str | None,
    params: ChatParams,
    prompt_template_version: int,
    mode: str,
    marker_map: Mapping[str, MarkerTarget],
    index_versions: Mapping[int, int],
    citations: Sequence[ValidatedCitation],
) -> dict[str, Any]:
    """Build the versioned provenance v1 object matching architecture §9 verbatim."""
    retrieved_entries = [
        {
            "chunk_id": str(target.chunk_id),
            "source_id": str(target.source_id),
            "index_version": target.index_version,
            "score": round(target.score, 6),
            "rank": target.rank,
            "marker": marker,
        }
        for marker, target in marker_map.items()
    ]
    return {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "chat_model": {
            "id": chat_model_id,
            "version": chat_model_version,
        },
        "generation_params": {
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
        },
        "prompt_template_version": prompt_template_version,
        "mode": mode,
        "retrieved": retrieved_entries,
        "index_versions": {str(sid): ver for sid, ver in index_versions.items()},
        "citations": [c.to_provenance_dict() for c in citations],
    }


def _has_active_sources(session: Session, *, owner_id: int, project_id: int) -> bool:
    found = session.scalar(
        select(Source.id)
        .where(
            Source.owner_id == owner_id,
            Source.project_id == project_id,
            Source.active_index_version.is_not(None),
        )
        .limit(1)
    )
    return found is not None


async def prepare_chat_turn(
    session: Session,
    engine: Engine,
    *,
    owner_id: int,
    project_id: int,
    message: str,
    mode: str,
    secrets: SecretsBox,
    conversation_id: int | None = None,
    include_notes: bool = False,
    temperature: float | None = DEFAULT_TEMPERATURE,
    max_tokens: int | None = None,
    chat_provider: ChatProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> PreparedChatTurn:
    """Validate, persist user turn, retrieve, budget-truncate, and compose prompt."""
    if mode not in VALID_CHAT_MODES:
        raise ValueError(f"Unsupported chat mode: {mode!r}")

    cleaned_message = message.strip()
    if not cleaned_message:
        raise ValueError("Message cannot be empty")

    if ProjectRepository(session, owner_id).get(project_id) is None:
        raise LookupError(f"Project {project_id} not found for owner {owner_id}")

    conv_repo = ConversationRepository(session, owner_id)
    msg_repo = MessageRepository(session, owner_id)

    if conversation_id is not None:
        conv = conv_repo.get(conversation_id)
        if conv is None or conv.project_id != project_id:
            raise LookupError(f"Conversation {conversation_id} not found")
        prior_messages = msg_repo.list_by_conversation(conv.id)
    else:
        conv = conv_repo.create(project_id, auto_title_from_message(cleaned_message))
        prior_messages = []

    resolved_chat = chat_provider or resolve_user_chat_provider(
        session, owner_id, secrets, transport=transport
    )
    resolved_emb = embedding_provider or resolve_user_embedding_provider(
        session, owner_id, secrets, transport=transport
    )
    budget = resolve_user_context_budget(session, owner_id)
    prompt_tpl = resolve_system_prompt(session, mode)

    # Persist the user message row now so conversation history is durable.
    user_msg = msg_repo.create(
        conversation_id=conv.id,
        role="user",
        content=cleaned_message,
        mode=mode,
    )
    session.commit()

    # Retrieval: skipped gracefully in assisted mode when 0 active sources exist.
    has_sources = _has_active_sources(session, owner_id=owner_id, project_id=project_id)
    retrieved_chunks: list[RetrievedChunk] = []
    if has_sources:
        ret = await retrieve(
            session,
            engine,
            owner_id=owner_id,
            project_id=project_id,
            query=cleaned_message,
            embedding_provider=resolved_emb,
        )
        retrieved_chunks = ret.chunks

    notes_pairs: list[tuple[str, str]] = []
    if include_notes:
        project_notes = NoteRepository(session, owner_id).list_by_project(project_id)
        notes_pairs = [(n.title, n.content) for n in project_notes]
    notes_block = format_notes_block(notes_pairs)

    token_counter = resolved_chat.estimate_tokens
    template_overhead = token_counter(prompt_tpl.template)
    notes_tokens = token_counter(notes_block) if notes_pairs else 0

    fitted_chunks, fitted_history = fit_chunks_and_history_to_budget(
        chunks=retrieved_chunks,
        history=prior_messages,
        user_message=cleaned_message,
        template_overhead_tokens=template_overhead,
        notes_tokens=notes_tokens,
        budget_tokens=budget,
        token_counter=token_counter,
    )

    assigned_pairs, marker_map = build_marker_map(fitted_chunks, prefix="S")
    sources_block = format_sources_block(assigned_pairs)
    system_prompt = render_system_prompt(
        prompt_tpl.template,
        sources_block=sources_block,
        notes_block=notes_block,
    )

    chat_messages = (
        ChatMessage(role="system", content=system_prompt),
        *fitted_history,
        ChatMessage(role="user", content=cleaned_message),
    )
    index_versions = {c.source_id: c.index_version for c in fitted_chunks}
    params = ChatParams(temperature=temperature, max_tokens=max_tokens)

    return PreparedChatTurn(
        owner_id=owner_id,
        project_id=project_id,
        conversation_id=conv.id,
        conversation_title=conv.title,
        user_message_id=user_msg.id,
        mode=mode,
        chat_provider=resolved_chat,
        chat_messages=chat_messages,
        chat_params=params,
        prompt_template_version=prompt_tpl.version,
        marker_map=marker_map,
        retrieved_chunks=tuple(fitted_chunks),
        index_versions=index_versions,
    )


def format_sse_event(event: str, data: Mapping[str, Any]) -> str:
    """Encode a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(dict(data), ensure_ascii=False)}\n\n"


_OPEN_THINK = "<think>"
_CLOSE_THINK = "</think>"


def _trailing_tag_prefix_len(text_lower: str, tag: str) -> int:
    """Length of the longest suffix of ``text_lower`` that is a strict prefix of ``tag``."""
    max_len = min(len(text_lower), len(tag) - 1)
    for size in range(max_len, 0, -1):
        if text_lower.endswith(tag[:size]):
            return size
    return 0


class _ThinkStreamSplitter:
    """Incremental parser separating ``<think>...</think>`` reasoning from answer tokens."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""
        self._trim_after_think = False

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Consume a token delta and return emitted ``(kind, text)`` pairs."""
        if not delta:
            return []
        self._pending += delta
        out: list[tuple[str, str]] = []

        while self._pending:
            lower = self._pending.lower()
            if self._in_think:
                idx = lower.find(_CLOSE_THINK)
                if idx != -1:
                    if idx > 0:
                        out.append(("reasoning", self._pending[:idx]))
                    self._pending = self._pending[idx + len(_CLOSE_THINK) :]
                    self._in_think = False
                    self._trim_after_think = True
                    continue
                keep = _trailing_tag_prefix_len(lower, _CLOSE_THINK)
                emit_len = len(self._pending) - keep
                if emit_len > 0:
                    out.append(("reasoning", self._pending[:emit_len]))
                    self._pending = self._pending[emit_len:]
                break

            if self._trim_after_think:
                stripped = self._pending.lstrip("\r\n")
                if not stripped:
                    self._pending = ""
                    break
                if stripped != self._pending:
                    self._pending = stripped
                    lower = self._pending.lower()
                if not lower.startswith(_OPEN_THINK) and _trailing_tag_prefix_len(
                    lower, _OPEN_THINK
                ) < len(self._pending):
                    self._trim_after_think = False

            idx = lower.find(_OPEN_THINK)
            if idx != -1:
                if idx > 0:
                    out.append(("token", self._pending[:idx]))
                    self._trim_after_think = False
                self._pending = self._pending[idx + len(_OPEN_THINK) :]
                self._in_think = True
                continue
            keep = _trailing_tag_prefix_len(lower, _OPEN_THINK)
            emit_len = len(self._pending) - keep
            if emit_len > 0:
                out.append(("token", self._pending[:emit_len]))
                self._pending = self._pending[emit_len:]
                self._trim_after_think = False
            break

        return out

    def flush(self) -> list[tuple[str, str]]:
        """Flush any buffered tail at end-of-stream."""
        if not self._pending:
            return []
        rest = self._pending
        self._pending = ""
        if self._in_think:
            return [("reasoning", rest)]
        if self._trim_after_think:
            rest = rest.lstrip("\r\n")
        return [("token", rest)] if rest else []


def split_think_tags(text: str) -> tuple[str | None, str]:
    """Extract ``<think>...</think>`` sections into ``(reasoning, answer)``."""
    if not text or "<think>" not in text.lower():
        return None, text
    splitter = _ThinkStreamSplitter()
    reasoning_parts: list[str] = []
    answer_parts: list[str] = []
    for kind, part in splitter.feed(text) + splitter.flush():
        if kind == "reasoning":
            reasoning_parts.append(part)
        else:
            answer_parts.append(part)
    reasoning = "".join(reasoning_parts).strip() or None
    return reasoning, "".join(answer_parts)


async def stream_chat_turn(
    turn: PreparedChatTurn,
    *,
    session_factory: sessionmaker[Session],
    error_translator: Callable[[str], str] | None = None,
) -> AsyncIterator[str]:
    """Stream SSE events: ``reasoning``/``token`` -> ``citations`` -> persist -> ``done``.

    Zero DB transactions remain open while streaming tokens from the chat provider.
    The assistant message row is persisted ONLY AFTER citation validation completes (§8).
    """
    buffer: list[str] = []
    reasoning_buffer: list[str] = []
    splitter = _ThinkStreamSplitter()
    model_version: str | None = turn.chat_provider.version

    try:
        async for ev in turn.chat_provider.stream(turn.chat_messages, turn.chat_params):
            if ev.type == "reasoning":
                if ev.delta:
                    reasoning_buffer.append(ev.delta)
                    yield format_sse_event("reasoning", {"delta": ev.delta})
            elif ev.type == "token":
                if ev.delta:
                    for kind, piece in splitter.feed(ev.delta):
                        if not piece:
                            continue
                        if kind == "reasoning":
                            reasoning_buffer.append(piece)
                            yield format_sse_event("reasoning", {"delta": piece})
                        else:
                            buffer.append(piece)
                            yield format_sse_event("token", {"delta": piece})
            elif ev.type == "finish":
                if ev.model_version:
                    model_version = ev.model_version
        for kind, piece in splitter.flush():
            if not piece:
                continue
            if kind == "reasoning":
                reasoning_buffer.append(piece)
                yield format_sse_event("reasoning", {"delta": piece})
            else:
                buffer.append(piece)
                yield format_sse_event("token", {"delta": piece})
    except ChatProviderError as exc:
        detail = error_translator(exc.code) if error_translator else exc.message
        yield format_sse_event(
            "error",
            {
                "error": exc.code,
                "detail": detail,
                "conversation_id": turn.conversation_id,
            },
        )
        return
    except Exception:
        logger.exception("chat stream failed", extra={"conversation_id": turn.conversation_id})
        detail = error_translator("provider_error") if error_translator else "Chat streaming failed"
        yield format_sse_event(
            "error",
            {
                "error": "provider_error",
                "detail": detail,
                "conversation_id": turn.conversation_id,
            },
        )
        return

    full_text = "".join(buffer)
    full_reasoning = "".join(reasoning_buffer).strip()
    validated_citations = validate_citations(full_text, turn.marker_map, mode=turn.mode)
    citations_payload = [c.to_dict() for c in validated_citations]
    used_sources = summarize_used_sources(validated_citations)

    provenance = build_provenance_v1(
        chat_model_id=turn.chat_provider.model_id,
        chat_model_version=model_version,
        params=turn.chat_params,
        prompt_template_version=turn.prompt_template_version,
        mode=turn.mode,
        marker_map=turn.marker_map,
        index_versions=turn.index_versions,
        citations=validated_citations,
    )
    if full_reasoning:
        provenance["reasoning"] = full_reasoning

    # Persist assistant message + validated citations + versioned provenance ONLY AFTER validation.
    session = session_factory()
    try:
        assistant_msg = MessageRepository(session, turn.owner_id).create(
            conversation_id=turn.conversation_id,
            role="assistant",
            content=full_text,
            mode=turn.mode,
            citations=citations_payload,
            provenance=provenance,
        )
        session.commit()
        assistant_message_id = assistant_msg.id
        assistant_created_at = assistant_msg.created_at
    finally:
        session.close()

    # Final SSE `citations` event delivered BEFORE `done` (§8).
    summary = citation_summary(validated_citations)
    yield format_sse_event(
        "citations",
        {
            "message_id": assistant_message_id,
            "citations": citations_payload,
            "sources": used_sources,
            "valid_count": summary["valid_count"],
            "invalid_count": summary["invalid_count"],
            "has_invalid": summary["has_invalid"],
        },
    )
    yield format_sse_event(
        "done",
        {
            "conversation_id": turn.conversation_id,
            "conversation_title": turn.conversation_title,
            "user_message_id": turn.user_message_id,
            "message_id": assistant_message_id,
            "created_at": assistant_created_at,
            "mode": turn.mode,
            "provenance": provenance,
        },
    )
