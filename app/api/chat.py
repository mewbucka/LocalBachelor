"""Chat SSE streaming & Conversations CRUD API (architecture §8, §9, §12; roadmap 5.2, 5.3)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.core.csrf import MAX_UPLOAD_BYTES
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import ChatAttachment, Conversation, Message, Source, User
from app.providers.chat import ChatProviderError, ReasoningEffort
from app.providers.common import estimate_tokens_fallback
from app.repositories.chat_attachments import ChatAttachmentRepository
from app.repositories.conversations import ConversationRepository, auto_title_from_message
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.projects import ProjectRepository
from app.services.chat import (
    estimate_conversation_context_usage,
    execute_chat_turn,
    format_sse_event,
    prepare_chat_turn,
    split_think_tags,
)
from app.services.citations import summarize_used_sources_from_dicts
from app.services.compaction import CompactionError, compact_conversation
from app.services.extractors import ExtractionError, parse_document
from app.services.prompts import VALID_CHAT_MODES
from app.services.runs import ActiveChatRun, ActiveRunManager, RunAlreadyActiveError

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

ALLOWED_ATTACHMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})
_UPLOAD_CHUNK_BYTES = 64 * 1024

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
    attachment_ids: list[int | str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=65536)
    reasoning_effort: ReasoningEffort = "auto"


def _parse_attachment_ids(raw_ids: Sequence[int | str]) -> list[int]:
    """Validate and deduplicate ``attachment_ids`` (accepting ints or numeric strings)."""
    parsed: list[int] = []
    seen: set[int] = set()
    for item in raw_ids:
        if isinstance(item, bool):
            raise ValueError("Invalid attachment_id")
        if isinstance(item, int):
            val = item
        elif isinstance(item, str) and item.strip().isdigit():
            val = int(item.strip())
        else:
            raise ValueError(f"Invalid attachment_id: {item!r}")
        if val <= 0:
            raise ValueError(f"Invalid attachment_id: {item!r}")
        if val not in seen:
            seen.add(val)
            parsed.append(val)
    return parsed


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


def serialize_attachment(att: ChatAttachment) -> dict[str, object]:
    return {
        "id": att.id,
        "filename": att.filename,
        "mime_type": att.mime_type,
        "token_estimate": att.token_estimate,
        "char_count": len(att.extracted_text),
    }


def serialize_message(
    msg: Message,
    attachments: Sequence[ChatAttachment] = (),
) -> dict[str, object]:
    citations = decode_json_field(msg.citations)
    provenance = decode_json_field(msg.provenance)
    used_sources: list[dict[str, object]] = (
        summarize_used_sources_from_dicts(citations)
        if isinstance(citations, list)
        else []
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
        "attachments": [serialize_attachment(a) for a in attachments],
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
async def delete_conversation(
    conversation_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete caller's conversation and its messages (stopping any active run first)."""
    current = _require_user(request, user)
    if ConversationRepository(db, current.id).get(conversation_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    run_manager: ActiveRunManager = request.app.state.run_manager
    await run_manager.stop_run(current.id, conversation_id)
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
    """List chronological messages (with validated citations, attachments, and mode)."""
    current = _require_user(request, user)
    if ConversationRepository(db, current.id).get(conversation_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    msgs = MessageRepository(db, current.id).list_by_conversation(conversation_id)
    att_map = ChatAttachmentRepository(db, current.id).list_by_message_ids([m.id for m in msgs])
    return [serialize_message(m, att_map.get(m.id, ())) for m in msgs]


# -- Direct full-document chat attachments (synchronous, no indexing) --------


@router.post("/api/projects/{project_id}/chat-attachments")
async def upload_chat_attachment(
    project_id: int,
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Extract plain text synchronously for direct chat context (zero indexing/embeddings/jobs)."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if ProjectRepository(db, current.id).get(project_id) is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    raw_name = (file.filename or "").strip()
    ext = Path(raw_name).suffix.lower()
    if not raw_name or ext not in ALLOWED_ATTACHMENT_EXTENSIONS:
        raise HTTPException(
            422,
            detail=translate("chat.attachments.error.unsupported_type", locale),
        )

    max_bytes = int(getattr(request.app.state, "max_upload_bytes", MAX_UPLOAD_BYTES))
    buf = bytearray()
    while True:
        piece = await file.read(_UPLOAD_CHUNK_BYTES)
        if not piece:
            break
        buf.extend(piece)
        if len(buf) > max_bytes:
            raise HTTPException(413, detail=translate("sources.error.too_large", locale))

    if not buf:
        raise HTTPException(422, detail=translate("sources.error.empty_file", locale))

    safe_name = Path(raw_name).name
    mime_type = (file.content_type or "application/octet-stream").split(";", 1)[0].strip()
    try:
        parsed = parse_document(
            bytes(buf),
            filename=safe_name,
            content_type=mime_type,
        )
    except ExtractionError:
        raise HTTPException(
            422,
            detail=translate("chat.attachments.error.extract_failed", locale),
        ) from None

    extracted_text = (parsed.text or "").strip()
    if not extracted_text:
        raise HTTPException(
            422,
            detail=translate("chat.attachments.error.empty_text", locale),
        )

    token_estimate = estimate_tokens_fallback(extracted_text)
    att = ChatAttachmentRepository(db, current.id).create(
        project_id=project_id,
        filename=safe_name,
        mime_type=mime_type or "application/octet-stream",
        extracted_text=extracted_text,
        token_estimate=token_estimate,
    )
    db.commit()
    return JSONResponse(status_code=201, content=serialize_attachment(att))


@router.delete("/api/chat-attachments/{attachment_id}")
def delete_chat_attachment(
    attachment_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete an unsent direct chat attachment owned by the caller."""
    current = _require_user(request, user)
    locale = request_locale(request)
    repo = ChatAttachmentRepository(db, current.id)
    att = repo.get(attachment_id)
    if att is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))
    if att.message_id is not None:
        raise HTTPException(
            409,
            detail=translate("chat.attachments.error.already_sent", locale),
        )
    repo.delete(attachment_id)
    db.commit()
    return {"deleted": True, "id": attachment_id}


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


# -- Detached background chat streaming & active runs (architecture §8, §12) -


@router.get("/api/runs/active")
def get_active_runs(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, list[int]]:
    """Return active generating conversation IDs and active indexing project IDs for caller."""
    current = _require_user(request, user)
    run_manager: ActiveRunManager = request.app.state.run_manager
    conv_ids = run_manager.active_conversation_ids(current.id)
    indexing_projects = sorted(
        {
            int(pid)
            for pid in db.scalars(
                select(Source.project_id)
                .where(
                    Source.owner_id == current.id,
                    Source.status.in_(("queued", "indexing")),
                )
                .distinct()
            )
        }
    )
    return {
        "conversation_ids": conv_ids,
        "project_ids": indexing_projects,
    }


@router.get("/api/conversations/{conversation_id}/stream")
async def stream_conversation_run(
    conversation_id: int,
    request: Request,
    user: User | None = Depends(get_current_user),
) -> StreamingResponse:
    """Replay buffered SSE events and tail live output for caller's active conversation run."""
    current = _require_user(request, user)
    locale = request_locale(request)
    session_factory = request.app.state.session_factory

    check_session: Session = session_factory()
    try:
        conv = ConversationRepository(check_session, current.id).get(conversation_id)
        if conv is None:
            raise HTTPException(404, detail=translate("error.not_found", locale))
    finally:
        check_session.close()

    run_manager: ActiveRunManager = request.app.state.run_manager
    active_run = run_manager.get_active(current.id, conversation_id)
    if active_run is not None:
        return StreamingResponse(
            active_run.subscribe(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Conversation-Id": str(conversation_id),
            },
        )

    async def _idle_stream() -> AsyncIterator[str]:
        yield format_sse_event(
            "done",
            {
                "conversation_id": conversation_id,
                "idle": True,
                "already_completed": True,
            },
        )

    return StreamingResponse(
        _idle_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Conversation-Id": str(conversation_id),
        },
    )


@router.post("/api/conversations/{conversation_id}/stop")
async def stop_conversation_run(
    conversation_id: int,
    request: Request,
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Cancel an active generation run for caller's conversation and persist partial output."""
    current = _require_user(request, user)
    locale = request_locale(request)
    session_factory = request.app.state.session_factory

    check_session: Session = session_factory()
    try:
        conv = ConversationRepository(check_session, current.id).get(conversation_id)
        if conv is None:
            raise HTTPException(404, detail=translate("error.not_found", locale))
    finally:
        check_session.close()

    run_manager: ActiveRunManager = request.app.state.run_manager
    stopped, message_id = await run_manager.stop_run(current.id, conversation_id)
    return {
        "stopped": stopped,
        "conversation_id": conversation_id,
        "message_id": message_id,
    }


@router.post("/api/chat")
async def chat_sse(
    body: ChatRequestPayload,
    request: Request,
    user: User | None = Depends(get_current_user),
) -> StreamingResponse:
    """Grounded or assisted chat SSE endpoint backed by a detached background task.

    Streams ``status``, ``reasoning``, ``token``, ``citations``, ``done``, and ``error`` events.
    """
    current = _require_user(request, user)
    locale = request_locale(request)

    if body.mode not in VALID_CHAT_MODES:
        raise HTTPException(422, detail=translate("chat.error.invalid_mode", locale))
    cleaned_message = body.message.strip()
    if not cleaned_message:
        raise HTTPException(422, detail=translate("chat.error.empty_message", locale))
    try:
        normalized_attachment_ids = _parse_attachment_ids(body.attachment_ids)
    except ValueError:
        raise HTTPException(422, detail=translate("error.not_found", locale)) from None

    session_factory = request.app.state.session_factory
    transport = _provider_transport(request)
    secrets = request.app.state.secrets
    engine = request.app.state.engine
    run_manager: ActiveRunManager = request.app.state.run_manager

    def _translate_err(code: str) -> str:
        key = _CHAT_ERROR_KEYS.get(code, "chat.error.provider_failed")
        return translate(key, locale)

    # Short DB transaction: verify ownership, verify attachments, reject duplicate active run (409),
    # create conversation if new, persist user message, bind attachments, and check auto-compaction.
    should_auto_compact = False
    prep_session: Session = session_factory()
    try:
        if ProjectRepository(prep_session, current.id).get(body.project_id) is None:
            raise HTTPException(404, detail=translate("error.not_found", locale))

        att_repo = ChatAttachmentRepository(prep_session, current.id)
        try:
            pending_attachments = att_repo.get_unsent_for_project(
                normalized_attachment_ids, project_id=body.project_id
            )
        except LookupError:
            raise HTTPException(404, detail=translate("error.not_found", locale)) from None
        pending_att_tokens = sum(att.token_estimate for att in pending_attachments)

        conv_repo = ConversationRepository(prep_session, current.id)
        if body.conversation_id is not None:
            conv = conv_repo.get(body.conversation_id)
            if conv is None or conv.project_id != body.project_id:
                raise HTTPException(404, detail=translate("error.not_found", locale))
            if run_manager.has_active(current.id, conv.id):
                raise HTTPException(
                    409,
                    detail=translate("chat.error.already_generating", locale),
                )
            est = estimate_conversation_context_usage(
                prep_session,
                owner_id=current.id,
                conversation_id=conv.id,
                mode=body.mode,
                include_notes=body.include_notes,
                extra_user_message=cleaned_message,
                extra_attachments_tokens=pending_att_tokens,
            )
            threshold = int(est.get("auto_compact_threshold_pct", 0))
            if (
                threshold > 0
                and est.get("can_compact") is True
                and float(est.get("percent", 0.0)) >= float(threshold)
            ):
                should_auto_compact = True
        else:
            conv = conv_repo.create(body.project_id, auto_title_from_message(cleaned_message))

        user_msg = MessageRepository(prep_session, current.id).create(
            conversation_id=conv.id,
            role="user",
            content=cleaned_message,
            mode=body.mode,
        )
        if normalized_attachment_ids:
            att_repo.bind_to_message(
                normalized_attachment_ids,
                project_id=body.project_id,
                conversation_id=conv.id,
                message_id=user_msg.id,
            )
        prep_session.commit()
        conv_id = conv.id
        conv_title = conv.title
        user_msg_id = user_msg.id
    finally:
        # CRITICAL: close DB session BEFORE spawning background task / opening SSE!
        prep_session.close()

    async def _run_background(run: ActiveChatRun) -> None:
        if should_auto_compact:
            run.publish(
                "status",
                {
                    "status": "compacting",
                    "conversation_id": conv_id,
                    "detail": translate("chat.context.compacting", locale),
                },
            )
            try:
                comp_res = await compact_conversation(
                    session_factory=session_factory,
                    owner_id=current.id,
                    conversation_id=conv_id,
                    secrets=secrets,
                    transport=transport,
                )
                run.publish(
                    "status",
                    {
                        "status": "compacted",
                        "conversation_id": conv_id,
                        "compacted_up_to_message_id": comp_res.compacted_up_to_message_id,
                        "detail": translate("chat.context.compacted_status", locale),
                    },
                )
            except asyncio.CancelledError:
                run.publish(
                    "done",
                    {
                        "conversation_id": conv_id,
                        "conversation_title": conv_title,
                        "user_message_id": user_msg_id,
                        "mode": body.mode,
                        "stopped": True,
                        "empty": True,
                    },
                )
                return
            except Exception:
                logger.warning(
                    "auto-compaction failed; falling back to budget truncation",
                    extra={"conversation_id": conv_id},
                    exc_info=True,
                )

        turn_session: Session = session_factory()
        try:
            turn = await prepare_chat_turn(
                turn_session,
                engine,
                owner_id=current.id,
                project_id=body.project_id,
                message=cleaned_message,
                mode=body.mode,
                secrets=secrets,
                conversation_id=conv_id,
                existing_user_message_id=user_msg_id,
                include_notes=body.include_notes,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                reasoning_effort=body.reasoning_effort,
                transport=transport,
            )
        except asyncio.CancelledError:
            run.publish(
                "done",
                {
                    "conversation_id": conv_id,
                    "conversation_title": conv_title,
                    "user_message_id": user_msg_id,
                    "mode": body.mode,
                    "stopped": True,
                    "empty": True,
                },
            )
            return
        except Exception:
            logger.exception("chat turn preparation failed", extra={"conversation_id": conv_id})
            run.publish(
                "error",
                {
                    "error": "provider_error",
                    "detail": _translate_err("provider_error"),
                    "conversation_id": conv_id,
                },
            )
            return
        finally:
            turn_session.close()

        msg_id = await execute_chat_turn(
            turn,
            session_factory=session_factory,
            emit=run.publish,
            error_translator=_translate_err,
        )
        run.persisted_message_id = msg_id

    try:
        active_run = run_manager.start_run(
            owner_id=current.id,
            project_id=body.project_id,
            conversation_id=conv_id,
            mode=body.mode,
            user_message_id=user_msg_id,
            runner=_run_background,
        )
    except RunAlreadyActiveError:
        raise HTTPException(
            409,
            detail=translate("chat.error.already_generating", locale),
        ) from None

    return StreamingResponse(
        active_run.subscribe(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Conversation-Id": str(conv_id),
        },
    )
