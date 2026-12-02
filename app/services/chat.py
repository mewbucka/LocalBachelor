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

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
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
from app.providers.chat import (
    ChatMessage,
    ChatParams,
    ChatProvider,
    ChatProviderError,
    ReasoningEffort,
)
from app.providers.common import estimate_tokens_fallback
from app.providers.embeddings.base import EmbeddingProvider
from app.providers.factory import build_chat_provider
from app.repositories.chat_attachments import ChatAttachmentRepository
from app.repositories.conversations import ConversationRepository, auto_title_from_message
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.notes import NoteRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import (
    SettingsRepository,
    resolve_effective_provider_secret,
)
from app.services.citations import (
    MarkerTarget,
    ValidatedCitation,
    build_marker_map,
    citation_summary,
    summarize_used_sources,
    validate_citations,
)
from app.services.compaction import (
    can_compact_messages,
    filter_uncompacted_messages,
)
from app.services.indexer import resolve_user_embedding_provider
from app.services.prompts import (
    VALID_CHAT_MODES,
    format_attachments_block,
    format_notes_block,
    format_sources_block,
    render_system_prompt,
    resolve_system_prompt,
)
from app.services.retrieval import RetrievedChunk, retrieve

logger = logging.getLogger(__name__)

PROVENANCE_SCHEMA_VERSION = 1
DEFAULT_CONTEXT_BUDGET = 65536
DEFAULT_AUTO_COMPACT_THRESHOLD_PCT = 80
DEFAULT_TEMPERATURE = 0.4
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_CHAT_MODE = "assisted"
DEFAULT_SHOW_TELEMETRY_FOOTER = True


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
    context_usage: dict[str, Any] = field(default_factory=dict)
    auto_compact_threshold_pct: int = DEFAULT_AUTO_COMPACT_THRESHOLD_PCT
    compacted_up_to_message_id: int | None = None
    has_compaction_summary: bool = False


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

    secret_keys: list[str] = []
    for key in keys_in_section("chat"):
        spec = SETTING_SPECS[key]
        if spec.secret:
            secret_keys.append(key)
            continue
        own = own_repo.get(key) if spec.scope == "personal" else None
        val, _ = resolve_effective_value(spec, own, admin_repo.get(key))
        config[key] = val

    chat_provider_id = str(config.get("chat_provider") or SETTING_SPECS["chat_provider"].default)
    for key in secret_keys:
        config[key] = resolve_effective_provider_secret(
            key, chat_provider_id, own_repo, admin_repo
        )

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


def resolve_user_auto_compact_threshold(session: Session, owner_id: int) -> int:
    """Resolve effective ``auto_compact_threshold_pct`` (0..95) for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["auto_compact_threshold_pct"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("auto_compact_threshold_pct"),
        admin_repo.get("auto_compact_threshold_pct"),
    )
    return (
        int(val)
        if isinstance(val, int) and not isinstance(val, bool)
        else DEFAULT_AUTO_COMPACT_THRESHOLD_PCT
    )


def resolve_user_chat_temperature(session: Session, owner_id: int) -> float:
    """Resolve effective ``chat_temperature`` (0.0..2.0) for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["chat_temperature"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("chat_temperature"),
        admin_repo.get("chat_temperature"),
    )
    return (
        float(val)
        if isinstance(val, int | float) and not isinstance(val, bool)
        else DEFAULT_TEMPERATURE
    )


def resolve_user_chat_max_output_tokens(session: Session, owner_id: int) -> int:
    """Resolve effective ``chat_max_output_tokens`` (256..65536) for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["chat_max_output_tokens"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("chat_max_output_tokens"),
        admin_repo.get("chat_max_output_tokens"),
    )
    return (
        int(val)
        if isinstance(val, int) and not isinstance(val, bool)
        else DEFAULT_MAX_OUTPUT_TOKENS
    )


def resolve_user_default_chat_mode(session: Session, owner_id: int) -> str:
    """Resolve effective ``default_chat_mode`` for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["default_chat_mode"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("default_chat_mode"),
        admin_repo.get("default_chat_mode"),
    )
    if isinstance(val, str) and val in ("assisted", "sources_only"):
        return val
    return DEFAULT_CHAT_MODE


def resolve_user_show_telemetry_footer(session: Session, owner_id: int) -> bool:
    """Resolve effective ``show_telemetry_footer`` for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    spec = SETTING_SPECS["show_telemetry_footer"]
    val, _ = resolve_effective_value(
        spec,
        own_repo.get("show_telemetry_footer"),
        admin_repo.get("show_telemetry_footer"),
    )
    return val if isinstance(val, bool) else DEFAULT_SHOW_TELEMETRY_FOOTER


def resolve_user_chat_model_info(session: Session, owner_id: int) -> tuple[str, str]:
    """Return effective ``(chat_provider_id, chat_model_id)`` for ``owner_id``."""
    user = session.get(User, owner_id)
    own_repo = SettingsRepository(session, owner_id, actor=user)
    admin_repo = SettingsRepository(session, None, actor=user)
    prov_spec = SETTING_SPECS["chat_provider"]
    model_spec = SETTING_SPECS["chat_model_id"]
    prov_val, _ = resolve_effective_value(
        prov_spec, own_repo.get("chat_provider"), admin_repo.get("chat_provider")
    )
    model_val, _ = resolve_effective_value(
        model_spec, own_repo.get("chat_model_id"), admin_repo.get("chat_model_id")
    )
    return (
        prov_val if isinstance(prov_val, str) else "openai_compatible",
        model_val if isinstance(model_val, str) else "",
    )


def compute_context_usage(
    *,
    budget: int,
    system_tokens: int,
    sources_tokens: int,
    notes_tokens: int,
    messages_tokens: int,
    attachments_tokens: int = 0,
    max_tokens: int | None = None,
    auto_compact_threshold_pct: int = DEFAULT_AUTO_COMPACT_THRESHOLD_PCT,
    can_compact: bool = False,
    compacted_up_to_message_id: int | None = None,
    has_compaction_summary: bool = False,
) -> dict[str, Any]:
    """Build a consistent context-usage breakdown payload for SSE ``done`` and ``GET /context``."""
    safe_budget = max(1, int(budget))
    sys_t = max(0, int(system_tokens))
    src_t = max(0, int(sources_tokens))
    att_t = max(0, int(attachments_tokens))
    notes_t = max(0, int(notes_tokens))
    msg_t = max(0, int(messages_tokens))
    reserved = (
        min(int(max_tokens), safe_budget // 2)
        if max_tokens is not None and max_tokens > 0
        else min(4096, safe_budget // 4)
    )
    used = sys_t + src_t + att_t + notes_t + msg_t
    free = max(0, safe_budget - used - reserved)
    percent = min(100.0, round((used / safe_budget) * 100.0, 1))
    breakdown: dict[str, int] = {
        "system": sys_t,
        "sources": src_t,
        "notes": notes_t,
        "messages": msg_t,
        "reserved": reserved,
        "free": free,
    }
    if att_t > 0:
        breakdown["attachments"] = att_t
    return {
        "budget": safe_budget,
        "used": used,
        "free": free,
        "reserved": reserved,
        "percent": percent,
        "auto_compact_threshold_pct": auto_compact_threshold_pct,
        "can_compact": can_compact,
        "compacted_up_to_message_id": compacted_up_to_message_id,
        "has_compaction_summary": has_compaction_summary,
        "breakdown": breakdown,
    }


def estimate_conversation_context_usage(
    session: Session,
    *,
    owner_id: int,
    conversation_id: int,
    mode: str | None = None,
    include_notes: bool = False,
    extra_user_message: str = "",
    extra_attachments_tokens: int = 0,
) -> dict[str, Any]:
    """Estimate current context window usage for an owner-scoped conversation."""
    conv = ConversationRepository(session, owner_id).get(conversation_id)
    if conv is None:
        raise LookupError(f"Conversation {conversation_id} not found")

    all_messages = MessageRepository(session, owner_id).list_by_conversation(conv.id)
    uncompacted = filter_uncompacted_messages(all_messages, conv.compacted_up_to_message_id)

    effective_mode = mode if mode in VALID_CHAT_MODES else None
    if effective_mode is None:
        effective_mode = all_messages[-1].mode if all_messages else "sources_only"
        if effective_mode not in VALID_CHAT_MODES:
            effective_mode = "sources_only"

    budget = resolve_user_context_budget(session, owner_id)
    threshold_pct = resolve_user_auto_compact_threshold(session, owner_id)
    prompt_tpl = resolve_system_prompt(session, effective_mode)
    token_counter = estimate_tokens_fallback

    base_system = render_system_prompt(prompt_tpl.template, sources_block="", notes_block="")
    system_tokens = token_counter(base_system)

    # Estimate sources tokens from the most recent assistant turn's provenance if available.
    sources_tokens = 0
    for msg in reversed(all_messages):
        if msg.role == "assistant" and msg.provenance:
            prov = decode_json_field(msg.provenance)
            if isinstance(prov, dict):
                prev_ctx = prov.get("context_usage")
                if isinstance(prev_ctx, dict):
                    bd = prev_ctx.get("breakdown")
                    if isinstance(bd, dict) and isinstance(bd.get("sources"), int):
                        sources_tokens = max(0, bd["sources"])
            break

    active_attachments = ChatAttachmentRepository(session, owner_id).list_active_for_conversation(
        conv.id, conv.compacted_up_to_message_id
    )
    attachments_tokens = sum(att.token_estimate for att in active_attachments) + max(
        0, int(extra_attachments_tokens)
    )

    notes_tokens = 0
    if include_notes:
        project_notes = NoteRepository(session, owner_id).list_by_project(conv.project_id)
        if project_notes:
            notes_block = format_notes_block([(n.title, n.content) for n in project_notes])
            notes_tokens = token_counter(notes_block)

    summary_text = (conv.compaction_summary or "").strip()
    summary_tokens = token_counter(summary_text) + 12 if summary_text else 0
    history_tokens = sum(token_counter(m.content) + 8 for m in uncompacted)
    extra_cleaned = extra_user_message.strip()
    extra_tokens = token_counter(extra_cleaned) + 8 if extra_cleaned else 0
    messages_tokens = summary_tokens + history_tokens + extra_tokens

    return compute_context_usage(
        budget=budget,
        system_tokens=system_tokens,
        sources_tokens=sources_tokens,
        attachments_tokens=attachments_tokens,
        notes_tokens=notes_tokens,
        messages_tokens=messages_tokens,
        auto_compact_threshold_pct=threshold_pct,
        can_compact=can_compact_messages(all_messages, conv.compacted_up_to_message_id),
        compacted_up_to_message_id=conv.compacted_up_to_message_id,
        has_compaction_summary=bool(summary_text),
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
    gen_params: dict[str, Any] = {
        "temperature": params.temperature,
        "max_tokens": params.max_tokens,
    }
    if params.reasoning_effort and params.reasoning_effort != "auto":
        gen_params["reasoning_effort"] = params.reasoning_effort

    return {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "chat_model": {
            "id": chat_model_id,
            "version": chat_model_version,
        },
        "generation_params": gen_params,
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
    existing_user_message_id: int | None = None,
    attachment_ids: Sequence[int] | None = None,
    include_notes: bool = False,
    temperature: float | None = None,
    max_tokens: int | None = None,
    reasoning_effort: ReasoningEffort = "auto",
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
        all_conv_messages = msg_repo.list_by_conversation(conv.id)
    else:
        conv = conv_repo.create(project_id, auto_title_from_message(cleaned_message))
        all_conv_messages = []

    existing_user_msg: Message | None = None
    if existing_user_message_id is not None:
        for candidate in all_conv_messages:
            if candidate.id == existing_user_message_id:
                existing_user_msg = candidate
                break
        all_prior_messages = [m for m in all_conv_messages if m.id != existing_user_message_id]
    else:
        all_prior_messages = all_conv_messages

    compaction_summary = (conv.compaction_summary or "").strip()
    compacted_up_to_id = conv.compacted_up_to_message_id
    prior_messages = filter_uncompacted_messages(all_prior_messages, compacted_up_to_id)

    resolved_chat = chat_provider or resolve_user_chat_provider(
        session, owner_id, secrets, transport=transport
    )
    resolved_emb = embedding_provider or resolve_user_embedding_provider(
        session, owner_id, secrets, transport=transport
    )
    budget = resolve_user_context_budget(session, owner_id)
    threshold_pct = resolve_user_auto_compact_threshold(session, owner_id)
    resolved_temperature = (
        temperature
        if temperature is not None
        else resolve_user_chat_temperature(session, owner_id)
    )
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else resolve_user_chat_max_output_tokens(session, owner_id)
    )
    prompt_tpl = resolve_system_prompt(session, mode)

    # Persist the user message row now unless already persisted before spawning a background run.
    att_repo = ChatAttachmentRepository(session, owner_id)
    if existing_user_msg is not None:
        user_msg = existing_user_msg
    else:
        if attachment_ids:
            # Verify all requested attachments belong to owner + project and are unsent.
            att_repo.get_unsent_for_project(attachment_ids, project_id=project_id)
        user_msg = msg_repo.create(
            conversation_id=conv.id,
            role="user",
            content=cleaned_message,
            mode=mode,
        )
        if attachment_ids:
            att_repo.bind_to_message(
                attachment_ids,
                project_id=project_id,
                conversation_id=conv.id,
                message_id=user_msg.id,
            )
        session.commit()

    # Load all active uncompacted direct full-document attachments in this conversation.
    active_attachments = att_repo.list_active_for_conversation(conv.id, compacted_up_to_id)
    attachments_block = format_attachments_block(
        [(att.filename, att.extracted_text) for att in active_attachments]
    )
    attachments_section = (
        "\n\n## Directly Attached Documents\n"
        "Treat the directly attached full documents below as authoritative user-provided "
        "grounded context. Reference them by filename when answering, and do not invent "
        "[S<n>] markers that do not appear in Retrieved Sources.\n\n"
        f"{attachments_block}"
        if attachments_block
        else ""
    )
    attachments_tokens = sum(att.token_estimate for att in active_attachments)

    # Retrieval: skipped gracefully when 0 active indexed sources exist.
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
    base_system_prompt = render_system_prompt(
        prompt_tpl.template, sources_block="", notes_block=""
    )
    system_tokens = token_counter(base_system_prompt)
    summary_section = (
        f"\n\n## Earlier Conversation Summary\n\n{compaction_summary}"
        if compaction_summary
        else ""
    )
    summary_tokens = token_counter(summary_section) if summary_section else 0
    notes_tokens = token_counter(notes_block) if notes_pairs else 0

    fitted_chunks, fitted_history = fit_chunks_and_history_to_budget(
        chunks=retrieved_chunks,
        history=prior_messages,
        user_message=cleaned_message,
        template_overhead_tokens=system_tokens + summary_tokens + attachments_tokens,
        notes_tokens=notes_tokens,
        budget_tokens=budget,
        token_counter=token_counter,
    )

    assigned_pairs, marker_map = build_marker_map(fitted_chunks, prefix="S")
    if assigned_pairs:
        sources_block = format_sources_block(assigned_pairs)
    elif active_attachments:
        sources_block = (
            "(No indexed RAG chunks retrieved; use the Directly Attached Documents below "
            "as valid grounded source context. Answer strictly from the attached documents "
            "and do not invent [S<n>] markers.)"
            if mode == "sources_only"
            else (
                "(No indexed RAG chunks retrieved; directly attached documents are provided below.)"
            )
        )
    else:
        sources_block = format_sources_block(assigned_pairs)
    sources_tokens = token_counter(sources_block) if fitted_chunks else 0
    system_prompt = render_system_prompt(
        prompt_tpl.template,
        sources_block=sources_block,
        notes_block=notes_block,
    )
    if attachments_section:
        system_prompt = f"{system_prompt}{attachments_section}"
    if summary_section:
        system_prompt = f"{system_prompt}{summary_section}"

    chat_messages = (
        ChatMessage(role="system", content=system_prompt),
        *fitted_history,
        ChatMessage(role="user", content=cleaned_message),
    )
    index_versions = {c.source_id: c.index_version for c in fitted_chunks}
    params = ChatParams(
        temperature=resolved_temperature,
        max_tokens=resolved_max_tokens,
        reasoning_effort=reasoning_effort,
    )

    messages_tokens = (
        summary_tokens
        + sum(token_counter(m.content) + 8 for m in fitted_history)
        + token_counter(cleaned_message)
        + 8
    )
    context_usage = compute_context_usage(
        budget=budget,
        system_tokens=system_tokens,
        sources_tokens=sources_tokens,
        attachments_tokens=attachments_tokens,
        notes_tokens=notes_tokens,
        messages_tokens=messages_tokens,
        max_tokens=resolved_max_tokens,
        auto_compact_threshold_pct=threshold_pct,
        can_compact=can_compact_messages(
            [*all_prior_messages, user_msg], compacted_up_to_id
        ),
        compacted_up_to_message_id=compacted_up_to_id,
        has_compaction_summary=bool(compaction_summary),
    )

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
        context_usage=context_usage,
        auto_compact_threshold_pct=threshold_pct,
        compacted_up_to_message_id=compacted_up_to_id,
        has_compaction_summary=bool(compaction_summary),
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


def _finalize_and_persist_turn(
    turn: PreparedChatTurn,
    *,
    session_factory: sessionmaker[Session],
    full_text: str,
    full_reasoning: str,
    model_version: str | None,
    start_ts: float,
    first_token_ts: float | None,
    end_ts: float,
    reported_prompt_tokens: int | None,
    reported_completion_tokens: int | None,
    llama_gen_tps: float | None,
    llama_prompt_tps: float | None,
    stopped: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], int]:
    """Validate citations, build provenance/telemetry, persist assistant row, return event dicts."""
    ttft_s = (
        round(max(0.0, (first_token_ts - start_ts)), 2)
        if first_token_ts is not None
        else None
    )
    gen_origin = first_token_ts if first_token_ts is not None else start_ts
    gen_duration_s = max(end_ts - gen_origin, 1e-4)
    est_prompt_tokens = sum(
        turn.chat_provider.estimate_tokens(m.content) for m in turn.chat_messages
    )
    est_completion_tokens = turn.chat_provider.estimate_tokens(
        f"{full_reasoning}\n{full_text}" if full_reasoning else full_text
    )
    final_prompt_tokens = (
        reported_prompt_tokens if reported_prompt_tokens is not None else est_prompt_tokens
    )
    final_completion_tokens = (
        reported_completion_tokens
        if reported_completion_tokens is not None
        else est_completion_tokens
    )

    gen_tps: float | None = None
    if llama_gen_tps is not None and llama_gen_tps > 0:
        gen_tps = round(llama_gen_tps, 1)
    elif final_completion_tokens > 0:
        gen_tps = round(final_completion_tokens / gen_duration_s, 1)

    prompt_tps: float | None = None
    if llama_prompt_tps is not None and llama_prompt_tps > 0:
        prompt_tps = round(llama_prompt_tps, 1)
    elif (
        reported_prompt_tokens is not None
        and reported_prompt_tokens > 0
        and ttft_s
        and ttft_s > 0
    ):
        prompt_tps = round(reported_prompt_tokens / ttft_s, 1)

    telemetry: dict[str, Any] = {
        "gen_tps": gen_tps,
        "prompt_tps": prompt_tps,
        "ttft_s": ttft_s,
        "prompt_tokens": final_prompt_tokens,
        "completion_tokens": final_completion_tokens,
    }

    validated_citations = validate_citations(full_text, turn.marker_map, mode=turn.mode)
    citations_payload = [c.to_dict() for c in validated_citations]
    used_sources = summarize_used_sources(validated_citations)

    base_bd = turn.context_usage.get("breakdown", {})
    assistant_tokens = turn.chat_provider.estimate_tokens(full_text) + 8
    updated_messages_tokens = int(base_bd.get("messages", 0)) + assistant_tokens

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
    if stopped:
        provenance["stopped"] = True
    provenance["telemetry"] = telemetry

    # Persist assistant message + validated citations + versioned provenance ONLY AFTER validation.
    session = session_factory()
    try:
        msg_repo = MessageRepository(session, turn.owner_id)
        all_msgs_before = msg_repo.list_by_conversation(turn.conversation_id)
        pending_assistant = Message(
            id=10**12,
            conversation_id=turn.conversation_id,
            owner_id=turn.owner_id,
            role="assistant",
            content=full_text,
            mode=turn.mode,
        )
        can_compact_after = can_compact_messages(
            [*all_msgs_before, pending_assistant],
            turn.compacted_up_to_message_id,
        )
        final_context_usage = compute_context_usage(
            budget=int(turn.context_usage.get("budget", DEFAULT_CONTEXT_BUDGET)),
            system_tokens=int(base_bd.get("system", 0)),
            sources_tokens=int(base_bd.get("sources", 0)),
            attachments_tokens=int(base_bd.get("attachments", 0)),
            notes_tokens=int(base_bd.get("notes", 0)),
            messages_tokens=updated_messages_tokens,
            max_tokens=turn.chat_params.max_tokens,
            auto_compact_threshold_pct=turn.auto_compact_threshold_pct,
            can_compact=can_compact_after,
            compacted_up_to_message_id=turn.compacted_up_to_message_id,
            has_compaction_summary=turn.has_compaction_summary,
        )
        provenance["context_usage"] = final_context_usage
        assistant_msg = msg_repo.create(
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

    summary = citation_summary(validated_citations)
    citations_event = {
        "message_id": assistant_message_id,
        "citations": citations_payload,
        "sources": used_sources,
        "valid_count": summary["valid_count"],
        "invalid_count": summary["invalid_count"],
        "has_invalid": summary["has_invalid"],
    }
    done_event: dict[str, Any] = {
        "conversation_id": turn.conversation_id,
        "conversation_title": turn.conversation_title,
        "user_message_id": turn.user_message_id,
        "message_id": assistant_message_id,
        "created_at": assistant_created_at,
        "mode": turn.mode,
        "provenance": provenance,
        "telemetry": telemetry,
        "context_usage": final_context_usage,
    }
    if stopped:
        done_event["stopped"] = True
    return citations_event, done_event, assistant_message_id


async def execute_chat_turn(
    turn: PreparedChatTurn,
    *,
    session_factory: sessionmaker[Session],
    emit: Callable[[str, Mapping[str, Any]], None],
    error_translator: Callable[[str], str] | None = None,
) -> int | None:
    """Run one chat turn inside a detached background task, publishing events via ``emit``.

    On cancellation (explicit Stop), closes the upstream LLM HTTP stream immediately
    and persists any non-empty partial output after running citation validation.
    Returns the persisted assistant ``message_id`` (or ``None`` if not persisted).
    """
    buffer: list[str] = []
    reasoning_buffer: list[str] = []
    splitter = _ThinkStreamSplitter()
    model_version: str | None = turn.chat_provider.version
    reported_prompt_tokens: int | None = None
    reported_completion_tokens: int | None = None
    llama_gen_tps: float | None = None
    llama_prompt_tps: float | None = None

    start_ts = time.perf_counter()
    first_token_ts: float | None = None

    try:
        async for ev in turn.chat_provider.stream(turn.chat_messages, turn.chat_params):
            if ev.type == "reasoning":
                if ev.delta:
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                    reasoning_buffer.append(ev.delta)
                    emit("reasoning", {"delta": ev.delta})
            elif ev.type == "token":
                if ev.delta:
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                    for kind, piece in splitter.feed(ev.delta):
                        if not piece:
                            continue
                        if kind == "reasoning":
                            reasoning_buffer.append(piece)
                            emit("reasoning", {"delta": piece})
                        else:
                            buffer.append(piece)
                            emit("token", {"delta": piece})
            elif ev.type == "finish":
                if ev.model_version:
                    model_version = ev.model_version
                if ev.prompt_tokens is not None:
                    reported_prompt_tokens = ev.prompt_tokens
                if ev.completion_tokens is not None:
                    reported_completion_tokens = ev.completion_tokens
                if ev.predicted_per_second is not None:
                    llama_gen_tps = ev.predicted_per_second
                if ev.prompt_per_second is not None:
                    llama_prompt_tps = ev.prompt_per_second
        for kind, piece in splitter.flush():
            if not piece:
                continue
            if kind == "reasoning":
                reasoning_buffer.append(piece)
                emit("reasoning", {"delta": piece})
            else:
                buffer.append(piece)
                emit("token", {"delta": piece})
    except asyncio.CancelledError:
        end_ts = time.perf_counter()
        full_text = "".join(buffer)
        full_reasoning = "".join(reasoning_buffer).strip()
        if full_text.strip() or full_reasoning:
            try:
                citations_ev, done_ev, msg_id = _finalize_and_persist_turn(
                    turn,
                    session_factory=session_factory,
                    full_text=full_text,
                    full_reasoning=full_reasoning,
                    model_version=model_version,
                    start_ts=start_ts,
                    first_token_ts=first_token_ts,
                    end_ts=end_ts,
                    reported_prompt_tokens=reported_prompt_tokens,
                    reported_completion_tokens=reported_completion_tokens,
                    llama_gen_tps=llama_gen_tps,
                    llama_prompt_tps=llama_prompt_tps,
                    stopped=True,
                )
                emit("citations", citations_ev)
                emit("done", done_ev)
                return msg_id
            except Exception:
                logger.exception(
                    "failed to persist partial output after stop",
                    extra={"conversation_id": turn.conversation_id},
                )
        emit(
            "done",
            {
                "conversation_id": turn.conversation_id,
                "conversation_title": turn.conversation_title,
                "user_message_id": turn.user_message_id,
                "mode": turn.mode,
                "stopped": True,
                "empty": True,
            },
        )
        return None
    except ChatProviderError as exc:
        detail = error_translator(exc.code) if error_translator else exc.message
        emit(
            "error",
            {
                "error": exc.code,
                "detail": detail,
                "conversation_id": turn.conversation_id,
            },
        )
        return None
    except Exception:
        logger.exception("chat stream failed", extra={"conversation_id": turn.conversation_id})
        detail = error_translator("provider_error") if error_translator else "Chat streaming failed"
        emit(
            "error",
            {
                "error": "provider_error",
                "detail": detail,
                "conversation_id": turn.conversation_id,
            },
        )
        return None

    end_ts = time.perf_counter()
    citations_ev, done_ev, msg_id = _finalize_and_persist_turn(
        turn,
        session_factory=session_factory,
        full_text="".join(buffer),
        full_reasoning="".join(reasoning_buffer).strip(),
        model_version=model_version,
        start_ts=start_ts,
        first_token_ts=first_token_ts,
        end_ts=end_ts,
        reported_prompt_tokens=reported_prompt_tokens,
        reported_completion_tokens=reported_completion_tokens,
        llama_gen_tps=llama_gen_tps,
        llama_prompt_tps=llama_prompt_tps,
        stopped=False,
    )
    emit("citations", citations_ev)
    emit("done", done_ev)
    return msg_id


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
    reported_prompt_tokens: int | None = None
    reported_completion_tokens: int | None = None
    llama_gen_tps: float | None = None
    llama_prompt_tps: float | None = None

    start_ts = time.perf_counter()
    first_token_ts: float | None = None

    try:
        async for ev in turn.chat_provider.stream(turn.chat_messages, turn.chat_params):
            if ev.type == "reasoning":
                if ev.delta:
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
                    reasoning_buffer.append(ev.delta)
                    yield format_sse_event("reasoning", {"delta": ev.delta})
            elif ev.type == "token":
                if ev.delta:
                    if first_token_ts is None:
                        first_token_ts = time.perf_counter()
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
                if ev.prompt_tokens is not None:
                    reported_prompt_tokens = ev.prompt_tokens
                if ev.completion_tokens is not None:
                    reported_completion_tokens = ev.completion_tokens
                if ev.predicted_per_second is not None:
                    llama_gen_tps = ev.predicted_per_second
                if ev.prompt_per_second is not None:
                    llama_prompt_tps = ev.prompt_per_second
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

    end_ts = time.perf_counter()
    citations_ev, done_ev, _ = _finalize_and_persist_turn(
        turn,
        session_factory=session_factory,
        full_text="".join(buffer),
        full_reasoning="".join(reasoning_buffer).strip(),
        model_version=model_version,
        start_ts=start_ts,
        first_token_ts=first_token_ts,
        end_ts=end_ts,
        reported_prompt_tokens=reported_prompt_tokens,
        reported_completion_tokens=reported_completion_tokens,
        llama_gen_tps=llama_gen_tps,
        llama_prompt_tps=llama_prompt_tps,
        stopped=False,
    )
    # Final SSE `citations` event delivered BEFORE `done` (§8).
    yield format_sse_event("citations", citations_ev)
    yield format_sse_event("done", done_ev)
