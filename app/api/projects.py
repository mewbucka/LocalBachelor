"""Projects CRUD API + workspace page (architecture §11, §12; roadmap 3.2)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from app.api.chat import serialize_conversation, serialize_message
from app.api.sources import serialize_project_sources
from app.core.auth import get_current_user
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import Project, User
from app.providers.common import detect_reasoning_support, estimate_tokens_fallback
from app.repositories.chat_attachments import ChatAttachmentRepository
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.chat import (
    compute_context_usage,
    estimate_conversation_context_usage,
    resolve_user_auto_compact_threshold,
    resolve_user_chat_max_output_tokens,
    resolve_user_chat_model_info,
    resolve_user_context_budget,
    resolve_user_default_chat_mode,
    resolve_user_show_telemetry_footer,
)
from app.services.prompts import render_system_prompt, resolve_system_prompt

router = APIRouter(tags=["projects"])


class ProjectPayload(BaseModel):
    name: str


def _project_dict(project: Project) -> dict[str, object]:
    return {
        "id": project.id,
        "name": project.name,
        "created_at": project.created_at,
    }


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


# -- REST API (owner-scoped) -------------------------------------------------


@router.get("/api/projects")
def list_projects(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List the caller's own projects."""
    current = _require_user(request, user)
    projects = ProjectRepository(db, current.id).list()
    return [_project_dict(p) for p in projects]


def _is_form(request: Request) -> bool:
    """True for a form-encoded browser submission; else the JSON API path."""
    ctype = request.headers.get("content-type", "").lower()
    return ctype.startswith("application/x-www-form-urlencoded") or ctype.startswith(
        "multipart/form-data"
    )


@router.post("/api/projects")
async def create_project(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Response:
    """Create a project owned by the caller (JSON 201 or form 303 redirect)."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if _is_form(request):
        form = await request.form()
        raw_name = form.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
        try:
            project = ProjectRepository(db, current.id).create(name)
        except ValueError:
            raise HTTPException(422, detail=translate("projects.error.name", locale)) from None
        return RedirectResponse(f"/projects/{project.id}", status_code=303)

    try:
        body = ProjectPayload.model_validate_json(await request.body())
    except PydanticValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc
    try:
        project = ProjectRepository(db, current.id).create(body.name)
    except ValueError:
        raise HTTPException(422, detail=translate("projects.error.name", locale)) from None
    return JSONResponse(status_code=201, content=_project_dict(project))


@router.get("/api/projects/{project_id}")
def get_project(
    project_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Fetch one project belonging to the caller (404 otherwise)."""
    current = _require_user(request, user)
    project = ProjectRepository(db, current.id).get(project_id)
    if project is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    return _project_dict(project)


@router.patch("/api/projects/{project_id}")
def update_project(
    project_id: int,
    body: ProjectPayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Rename a project belonging to the caller."""
    current = _require_user(request, user)
    locale = request_locale(request)
    try:
        project = ProjectRepository(db, current.id).rename(project_id, body.name)
    except ValueError:
        raise HTTPException(422, detail=translate("projects.error.name", locale)) from None
    if project is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))
    return _project_dict(project)


@router.delete("/api/projects/{project_id}")
def delete_project(
    project_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete a project belonging to the caller."""
    current = _require_user(request, user)
    if not ProjectRepository(db, current.id).delete(project_id):
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    return {"deleted": True, "id": project_id}


# -- Project workspace page --------------------------------------------------


@router.get("/projects/{project_id}")
def project_page(
    project_id: int,
    request: Request,
    conversation: int | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Response:
    """Render one owner-scoped project inside the three-pane shell."""
    if user is None:
        if UserRepository(db, None).count() == 0:
            return RedirectResponse("/setup", status_code=303)
        return RedirectResponse("/login", status_code=303)

    repo = ProjectRepository(db, user.id)
    project = repo.get(project_id)
    if project is None:
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))

    raw_sources = SourceRepository(db, user.id).list_by_project(project.id)
    sources = serialize_project_sources(request, db, user, raw_sources)

    conv_repo = ConversationRepository(db, user.id)
    raw_convs = conv_repo.list_by_project(project.id)
    conversations = [serialize_conversation(c) for c in raw_convs]
    active_conv = None
    if conversation is not None:
        for c in raw_convs:
            if c.id == conversation:
                active_conv = c
                break
    elif raw_convs:
        active_conv = raw_convs[0]

    if active_conv is not None:
        raw_messages = MessageRepository(db, user.id).list_by_conversation(active_conv.id)
        att_map = ChatAttachmentRepository(db, user.id).list_by_message_ids(
            [m.id for m in raw_messages]
        )
        initial_messages = [serialize_message(m, att_map.get(m.id, ())) for m in raw_messages]
    else:
        initial_messages = []

    _, chat_model_id = resolve_user_chat_model_info(db, user.id)
    chat_supports_reasoning = detect_reasoning_support(chat_model_id)
    default_chat_mode = resolve_user_default_chat_mode(db, user.id)
    show_telemetry_footer = resolve_user_show_telemetry_footer(db, user.id)
    if active_conv is not None:
        initial_context_usage = estimate_conversation_context_usage(
            db,
            owner_id=user.id,
            conversation_id=active_conv.id,
        )
    else:
        prompt_tpl = resolve_system_prompt(db, default_chat_mode)
        base_system = render_system_prompt(prompt_tpl.template, sources_block="", notes_block="")
        initial_context_usage = compute_context_usage(
            budget=resolve_user_context_budget(db, user.id),
            system_tokens=estimate_tokens_fallback(base_system),
            sources_tokens=0,
            notes_tokens=0,
            messages_tokens=0,
            max_tokens=resolve_user_chat_max_output_tokens(db, user.id),
            auto_compact_threshold_pct=resolve_user_auto_compact_threshold(db, user.id),
            can_compact=False,
        )

    templates: Jinja2Templates = request.app.state.templates
    return templates.TemplateResponse(
        request=request,
        name="project.html",
        context={
            "project": project,
            "sources": sources,
            "conversations": conversations,
            "active_conversation_id": active_conv.id if active_conv is not None else None,
            "active_conversation_compacted_up_to": (
                active_conv.compacted_up_to_message_id if active_conv is not None else None
            ),
            "initial_messages": initial_messages,
            "initial_context_usage": initial_context_usage,
            "chat_supports_reasoning": chat_supports_reasoning,
            "default_chat_mode": default_chat_mode,
            "show_telemetry_footer": show_telemetry_footer,
            "sidebar_projects": repo.list(),
            "active_project_id": project.id,
            "is_admin": user.role == "admin",
        },
    )
