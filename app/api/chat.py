"""Chat SSE streaming & Conversations CRUD API (architecture §8, §9, §12; roadmap 5.2, 5.3)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import Conversation, Message, User
from app.providers.chat import ChatProviderError, ReasoningEffort
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.projects import ProjectRepository
from app.services.chat import (
    DEFAULT_TEMPERATURE,
    estimate_conversation_context_usage,
    format_sse_event,
    prepare_chat_turn,
    split_think_tags,
    stream_chat_turn,
)
from app.services.compaction import CompactionError, compact_conversation
from app.services.prompts import VALID_CHAT_MODES

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

_CHAT_ERROR_KEYS: dict[str, str] = {
    "not_configured": "chat.error.not_configured",
    "timeout": "settings.test.error.timeout",
    "connection_error": "settings.test.error.connection_error",
    "auth_error": "settings.test.error.auth_error",
    "model_not_found": "settings.test.error.model_not_found",
    "rate_limited": "settings.test.error.rate_limited",
    "http_error": "settings.test.error.http_error",
    "invalid_response": "settings.test.error.invalid_response",
    "provider_error": "chat.error.provider_failed",
}


class CreateConversationPayload(BaseModel):
    title: str | None = None


class RenameConversationPayload(BaseModel):
    title: str


class ChatRequestPayload(BaseModel):
    project_id: int
    conversation_id: int | None = None
    message: str
    mode: str = "sources_only"
    include_notes: bool = False
    temperature: float | None = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=32768)
    reasoning_effort: ReasoningEffort = "auto"


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


def _provider_transport(request: Request) -> httpx.AsyncBaseTransport | None:
    transport = getattr(request.app.state, "provider_transport", None)
    return transport if isinstance(transport, httpx.AsyncBaseTransport) else None


def serialize_conversation(conv: Conversation) -> dict[str, object]:
    return {
        "id": conv.id,
        "project_id": conv.project_id,
        "title": conv.title,
        "compacted_up_to_message_id": conv.compacted_up_to_message_id,
        "has_compaction_summary": bool((conv.compaction_summary or "").strip()),
        "created_at": conv.created_at,
    }


def serialize_message(msg: Message) -> dict[str, object]:
    citations = decode_json_field(msg.citations)
    provenance = decode_json_field(msg.provenance)
    used_sources: list[dict[str, object]] = []
    if isinstance(citations, list):
        seen: set[int] = set()
        for item in citations:
            if not isinstance(item, dict) or item.get("status") != "valid":
                continue
            sid = item.get("source_id")
            if isinstance(sid, int) and sid not in seen:
                seen.add(sid)
                used_sources.append(
                    {
                        "source_id": sid,
                        "source_title": item.get("source_title") or "",
                        "chunk_id": item.get("chunk_id"),
                        "marker": item.get("marker"),
                    }
                )
    reasoning: str | None = None
    content = msg.content
    if isinstance(provenance, dict) and isinstance(provenance.get("reasoning"), str):
        reasoning = provenance["reasoning"].strip() or None
    elif msg.role == "assistant":
        extracted_reasoning, cleaned_content = split_think_tags(content)
        if extracted_reasoning:
            reasoning = extracted_reasoning
            content = cleaned_content
    telemetry = (
        provenance.get("telemetry")
        if isinstance(provenance, dict) and isinstance(provenance.get("telemetry"), dict)
        else None
    )
    return {
        "id": msg.id,
        "conversation_id": msg.conversation_id,
        "role": msg.role,
        "content": content,
        "reasoning": reasoning,
        "mode": msg.mode,
        "citations": citations if isinstance(citations, list) else [],
        "sources": used_sources,
        "provenance": provenance if isinstance(provenance, dict) else None,
        "telemetry": telemetry,
        "created_at": msg.created_at,
    }


# -- Conversations CRUD (owner-scoped, Open Decision #4) ---------------------


@router.get("/api/projects/{project_id}/conversations")
def list_project_conversations(
    project_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List caller's conversations inside ``project_id``."""
    current = _require_user(request, user)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    convs = ConversationRepository(db, current.id).list_by_project(project_id)
    return [serialize_conversation(c) for c in convs]


@router.post("/api/projects/{project_id}/conversations")
def create_project_conversation(
    project_id: int,
    body: CreateConversationPayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Create a named conversation inside caller's project."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))
    title = (body.title or "").strip() or translate("chat.untitled", locale)
    try:
        conv = ConversationRepository(db, current.id).create(project_id, title)
    except ValueError:
        raise HTTPException(422, detail=translate("chat.error.invalid_title", locale)) from None
    db.commit()
    return JSONResponse(status_code=201, content=serialize_conversation(conv))


@router.patch("/api/conversations/{conversation_id}")
def rename_conversation(
    conversation_id: int,
    body: RenameConversationPayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Rename caller's conversation."""
    current = _require_user(request, user)
    locale = request_locale(request)
    try:
        conv = ConversationRepository(db, current.id).rename(conversation_id, body.title)
    except ValueError:
        raise HTTPException(422, detail=translate("chat.error.invalid_title", locale)) from None
    if conv is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))
    db.commit()
    return serialize_conversation(conv)


@router.delete("/api/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete caller's conversation and its messages."""
    current = _require_user(request, user)
    if not ConversationRepository(db, current.id).delete(conversation_id):
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    db.commit()
    return {"deleted": True, "id": conversation_id}


@router.get("/api/conversations/{conversation_id}/messages")
def list_conversation_messages(
    conversation_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List chronological messages (with validated citations + mode) in caller's conversation."""
    current = _require_user(request, user)
    if ConversationRepository(db, current.id).get(conversation_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    msgs = MessageRepository(db, current.id).list_by_conversation(conversation_id)
    return [serialize_message(m) for m in msgs]


@router.get("/api/conversations/{conversation_id}/context")
def get_conversation_context(
    conversation_id: int,
    request: Request,
    mode: str | None = Query(default=None),
    include_notes: bool = Query(default=False),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Return owner-scoped context window usage breakdown for ``conversation_id``."""
    current = _require_user(request, user)
    try:
        return estimate_conversation_context_usage(
            db,
            owner_id=current.id,
            conversation_id=conversation_id,
            mode=mode,
            include_notes=include_notes,
        )
    except LookupError:
        raise HTTPException(
            404, detail=translate("error.not_found", request_locale(request))
        ) from None


@router.post("/api/conversations/{conversation_id}/compact")
async def compact_conversation_endpoint(
    conversation_id: int,
    request: Request,
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Manually compact older turns of caller's conversation (non-destructive, CSRF-protected)."""
    current = _require_user(request, user)
    locale = request_locale(request)
    session_factory = request.app.state.session_factory

    try:
        result = await compact_conversation(
            session_factory=session_factory,
            owner_id=current.id,
            conversation_id=conversation_id,
            secrets=request.app.state.secrets,
            transport=_provider_transport(request),
        )
    except LookupError:
        raise HTTPException(404, detail=translate("error.not_found", locale)) from None
    except CompactionError as exc:
        if exc.code == "not_enough_history":
            raise HTTPException(
                422, detail=translate("chat.context.compact_not_enough", locale)
            ) from None
        raise HTTPException(
            502, detail=translate("chat.context.compact_failed", locale)
        ) from None
    except ChatProviderError as exc:
        key = _CHAT_ERROR_KEYS.get(exc.code, "chat.context.compact_failed")
        raise HTTPException(502, detail=translate(key, locale)) from None

    session = session_factory()
    try:
        usage = estimate_conversation_context_usage(
            session,
            owner_id=current.id,
            conversation_id=conversation_id,
        )
    finally:
        session.close()

    return {
        "compacted": True,
        "conversation_id": result.conversation_id,
        "compacted_up_to_message_id": result.compacted_up_to_message_id,
        "compacted_message_count": result.compacted_message_count,
        "kept_recent_count": result.kept_recent_count,
        "context_usage": usage,
    }


# -- Chat SSE endpoint (architecture §8, §12) --------------------------------


@router.post("/api/chat")
async def chat_sse(
    body: ChatRequestPayload,
    request: Request,
    user: User | None = Depends(get_current_user),
) -> StreamingResponse:
    """Grounded or assisted chat SSE endpoint.

    Streams ``status``, ``reasoning``, ``token``, ``citations``, ``done``, and ``error`` events.
    """
    current = _require_user(request, user)
    locale = request_locale(request)

    if body.mode not in VALID_CHAT_MODES:
        raise HTTPException(422, detail=translate("chat.error.invalid_mode", locale))
    if not body.message.strip():
        raise HTTPException(422, detail=translate("chat.error.empty_message", locale))

    session_factory = request.app.state.session_factory
    transport = _provider_transport(request)
    secrets = request.app.state.secrets
    engine = request.app.state.engine

    def _translate_err(code: str) -> str:
        key = _CHAT_ERROR_KEYS.get(code, "chat.error.provider_failed")
        return translate(key, locale)

    # Check if auto-compaction should trigger before preparing this turn.
    should_auto_compact = False
    if body.conversation_id is not None:
        check_session: Session = session_factory()
        try:
            if ProjectRepository(check_session, current.id).get(body.project_id) is None:
                raise HTTPException(404, detail=translate("error.not_found", locale))
            conv = ConversationRepository(check_session, current.id).get(body.conversation_id)
            if conv is None or conv.project_id != body.project_id:
                raise HTTPException(404, detail=translate("error.not_found", locale))
            est = estimate_conversation_context_usage(
                check_session,
                owner_id=current.id,
                conversation_id=body.conversation_id,
                mode=body.mode,
                include_notes=body.include_notes,
                extra_user_message=body.message,
            )
            threshold = int(est.get("auto_compact_threshold_pct", 0))
            if (
                threshold > 0
                and est.get("can_compact") is True
                and float(est.get("percent", 0.0)) >= float(threshold)
            ):
                should_auto_compact = True
        finally:
            check_session.close()

    if should_auto_compact and body.conversation_id is not None:
        conv_id_for_compact = body.conversation_id

        async def _auto_compact_then_stream() -> AsyncIterator[str]:
            yield format_sse_event(
                "status",
                {
                    "status": "compacting",
                    "conversation_id": conv_id_for_compact,
                    "detail": translate("chat.context.compacting", locale),
                },
            )
            try:
                comp_res = await compact_conversation(
                    session_factory=session_factory,
                    owner_id=current.id,
                    conversation_id=conv_id_for_compact,
                    secrets=secrets,
                    transport=transport,
                )
                yield format_sse_event(
                    "status",
                    {
                        "status": "compacted",
                        "conversation_id": conv_id_for_compact,
                        "compacted_up_to_message_id": comp_res.compacted_up_to_message_id,
                        "detail": translate("chat.context.compacted_status", locale),
                    },
                )
            except Exception:
                logger.warning(
                    "auto-compaction failed; falling back to budget truncation",
                    extra={"conversation_id": conv_id_for_compact},
                    exc_info=True,
                )

            prep_session: Session = session_factory()
            try:
                turn = await prepare_chat_turn(
                    prep_session,
                    engine,
                    owner_id=current.id,
                    project_id=body.project_id,
                    message=body.message,
                    mode=body.mode,
                    secrets=secrets,
                    conversation_id=conv_id_for_compact,
                    include_notes=body.include_notes,
                    temperature=body.temperature,
                    max_tokens=body.max_tokens,
                    reasoning_effort=body.reasoning_effort,
                    transport=transport,
                )
            finally:
                prep_session.close()

            async for frame in stream_chat_turn(
                turn,
                session_factory=session_factory,
                error_translator=_translate_err,
            ):
                yield frame

        return StreamingResponse(
            _auto_compact_then_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    session: Session = session_factory()
    try:
        turn = await prepare_chat_turn(
            session,
            engine,
            owner_id=current.id,
            project_id=body.project_id,
            message=body.message,
            mode=body.mode,
            secrets=secrets,
            conversation_id=body.conversation_id,
            include_notes=body.include_notes,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            reasoning_effort=body.reasoning_effort,
            transport=transport,
        )
    except LookupError:
        raise HTTPException(404, detail=translate("error.not_found", locale)) from None
    except ValueError:
        raise HTTPException(422, detail=translate("chat.error.empty_message", locale)) from None
    finally:
        # CRITICAL: close DB session BEFORE streaming SSE tokens over HTTP!
        session.close()

    return StreamingResponse(
        stream_chat_turn(
            turn,
            session_factory=session_factory,
            error_translator=_translate_err,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
