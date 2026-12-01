"""Notes CRUD API & live Notes page (architecture §3, §11, §12; roadmap 5.5)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import Message, Note, User
from app.repositories.conversations import auto_title_from_message
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.notes import NoteRepository
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository

router = APIRouter(tags=["notes"])


class CreateNotePayload(BaseModel):
    project_id: int
    title: str | None = None
    content: str | None = None
    message_id: int | None = None


class UpdateNotePayload(BaseModel):
    title: str | None = None
    content: str | None = None


def _require_user(request: Request, user: User | None) -> User:
    if user is None:
        raise HTTPException(
            status_code=401,
            detail=translate("auth.not_signed_in", request_locale(request)),
        )
    return user


def _format_saved_message_content(msg: Message) -> str:
    """Format an assistant message into note content while preserving its citations."""
    base = msg.content.strip()
    citations = decode_json_field(msg.citations)
    if not isinstance(citations, list):
        return base

    ref_lines: list[str] = []
    seen: set[str] = set()
    for item in citations:
        if not isinstance(item, dict) or item.get("status") != "valid":
            continue
        marker = str(item.get("marker", "")).strip()
        if not marker or marker in seen:
            continue
        seen.add(marker)
        title = str(item.get("source_title") or "").strip()
        page = item.get("page")
        heading = str(item.get("heading_path") or "").strip()
        meta: list[str] = []
        if title:
            meta.append(title)
        if isinstance(page, int):
            meta.append(f"p.{page}")
        if heading:
            meta.append(f"section {heading}")
        ref_lines.append(f"- [{marker}] {', '.join(meta) if meta else 'source'}")

    if not ref_lines:
        return base
    return f"{base}\n\nReferences:\n" + "\n".join(ref_lines)


def serialize_note(note: Note, project_names: dict[int, str] | None = None) -> dict[str, object]:
    return {
        "id": note.id,
        "project_id": note.project_id,
        "project_name": (project_names or {}).get(note.project_id, ""),
        "message_id": note.message_id,
        "title": note.title,
        "content": note.content,
        "created_at": note.created_at,
    }


# -- Notes REST API (owner-scoped) -------------------------------------------


@router.get("/api/notes")
def list_notes(
    request: Request,
    project_id: int | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> list[dict[str, object]]:
    """List caller's notes (all projects, or filtered to one caller-owned project)."""
    current = _require_user(request, user)
    proj_repo = ProjectRepository(db, current.id)
    projects = proj_repo.list()
    project_names = {p.id: p.name for p in projects}

    note_repo = NoteRepository(db, current.id)
    if project_id is not None:
        if project_id not in project_names:
            raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
        notes = note_repo.list_by_project(project_id)
    else:
        notes = note_repo.list_all()
    return [serialize_note(n, project_names) for n in notes]


@router.post("/api/notes")
def create_note(
    body: CreateNotePayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> JSONResponse:
    """Create a manual note or save an assistant answer (preserving citations)."""
    current = _require_user(request, user)
    locale = request_locale(request)

    proj = ProjectRepository(db, current.id).get(body.project_id)
    if proj is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    title = (body.title or "").strip()
    content = (body.content or "").strip()

    if body.message_id is not None:
        msg = MessageRepository(db, current.id).get(body.message_id)
        if msg is None:
            raise HTTPException(404, detail=translate("error.not_found", locale))
        if not content:
            content = _format_saved_message_content(msg)
        if not title:
            title = auto_title_from_message(msg.content, max_len=80)

    if not title:
        raise HTTPException(422, detail=translate("notes.error.title", locale))
    if not content:
        raise HTTPException(422, detail=translate("notes.error.content", locale))

    try:
        note = NoteRepository(db, current.id).create(
            project_id=proj.id,
            title=title,
            content=content,
            message_id=body.message_id,
        )
    except LookupError:
        raise HTTPException(404, detail=translate("error.not_found", locale)) from None
    except ValueError:
        raise HTTPException(422, detail=translate("notes.error.save", locale)) from None
    db.commit()
    return JSONResponse(status_code=201, content=serialize_note(note, {proj.id: proj.name}))


@router.patch("/api/notes/{note_id}")
def update_note(
    note_id: int,
    body: UpdateNotePayload,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Update title and/or content of caller's note."""
    current = _require_user(request, user)
    locale = request_locale(request)
    if body.title is None and body.content is None:
        raise HTTPException(422, detail=translate("notes.error.save", locale))
    try:
        note = NoteRepository(db, current.id).update(
            note_id,
            title=body.title,
            content=body.content,
        )
    except ValueError:
        raise HTTPException(422, detail=translate("notes.error.save", locale)) from None
    if note is None:
        raise HTTPException(404, detail=translate("error.not_found", locale))
    db.commit()
    proj = ProjectRepository(db, current.id).get(note.project_id)
    names = {proj.id: proj.name} if proj is not None else {}
    return serialize_note(note, names)


@router.delete("/api/notes/{note_id}")
def delete_note(
    note_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Delete caller's note."""
    current = _require_user(request, user)
    if not NoteRepository(db, current.id).delete(note_id):
        raise HTTPException(404, detail=translate("error.not_found", request_locale(request)))
    db.commit()
    return {"deleted": True, "id": note_id}


# -- Live Notes HTML page ----------------------------------------------------


@router.get("/notes")
def notes_page(
    request: Request,
    project_id: int | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Response:
    """Render the live owner-scoped Notes page inside the three-pane shell."""
    if user is None:
        if UserRepository(db, None).count() == 0:
            return RedirectResponse("/setup", status_code=303)
        return RedirectResponse("/login", status_code=303)

    proj_repo = ProjectRepository(db, user.id)
    projects = proj_repo.list()
    project_names = {p.id: p.name for p in projects}

    note_repo = NoteRepository(db, user.id)
    if project_id is not None and project_id in project_names:
        raw_notes = note_repo.list_by_project(project_id)
        selected_project_id: int | None = project_id
    else:
        raw_notes = note_repo.list_all()
        selected_project_id = None

    notes = [serialize_note(n, project_names) for n in raw_notes]
    templates: Jinja2Templates = request.app.state.templates
    return templates.TemplateResponse(
        request=request,
        name="notes.html",
        context={
            "notes": notes,
            "projects": projects,
            "selected_project_id": selected_project_id,
            "sidebar_projects": projects,
            "is_admin": user.role == "admin",
        },
    )
