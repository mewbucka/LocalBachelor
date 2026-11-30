"""The /settings page (roadmap 2.1, 2.6).

Renders the editable settings UI grouped by section (Chat / Embeddings /
Search / Ingestion / Interface), showing every registered key with its
effective value, source badge (own / admin-default / code-default), provider
pickers, masked API keys with keep/clear/re-enter semantics, and Test
Connection buttons. Admins can toggle between their personal settings and
shared admin defaults (``?scope=admin_default``).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.api.settings import _effective_entries, _secrets
from app.core.auth import get_current_user
from app.core.settings_registry import (
    CLEAR_TOKEN,
    MASKED,
    SECTION_ORDER,
    SETTING_SPECS,
    SettingSpec,
    keys_in_section,
)
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import User
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository

router = APIRouter(tags=["settings-page"])

#: Sections that expose a Test Connection button (task 2.6).
_TESTABLE_SECTIONS: frozenset[str] = frozenset({"chat", "embeddings", "search"})

#: Sections with a single local-first adapter picker in MVP (post-MVP adds more).
_STATIC_PROVIDER_PICKERS: dict[str, tuple[str, str]] = {
    "chat": ("settings.chat_provider", "openai_compatible"),
    "embeddings": ("settings.embedding_provider", "openai_compatible"),
}


#: Model ID keys that support ``/models`` auto-discovery in the UI.
_MODEL_DISCOVERY_KEYS: dict[str, str] = {
    "chat_model_id": "chat",
    "embedding_model_id": "embeddings",
}


def _input_type(spec: SettingSpec) -> str:
    if spec.secret:
        return "password"
    if spec.type == "enum":
        return "select"
    if spec.type == "int":
        return "number"
    return "text"


def _build_sections(
    entries: dict[str, dict[str, object]],
    locale: str,
    *,
    is_admin: bool,
    scope: str,
) -> list[dict[str, object]]:
    """Group effective entries into editable page sections with localized labels."""
    sections: list[dict[str, object]] = []
    for section in SECTION_ORDER:
        rows: list[dict[str, object]] = []
        section_editable = False
        for key in keys_in_section(section):
            spec = SETTING_SPECS[key]
            entry = entries[key]
            source = str(entry["source"])
            value = entry["value"]
            re_enter = entry.get("re_enter_required") is True
            editable = is_admin or spec.scope == "personal"
            if editable:
                section_editable = True

            is_secret_stored = spec.secret and value == MASKED
            raw_value = "" if spec.secret else ("" if value is None else str(value))
            if spec.secret:
                placeholder = (
                    MASKED
                    if is_secret_stored
                    else translate("settings.not_set", locale)
                )
            else:
                placeholder = ""

            options = (
                [
                    {
                        "value": opt,
                        "label": translate(f"settings.enum.{spec.name}.{opt}", locale),
                    }
                    for opt in spec.enum_values
                ]
                if spec.type == "enum"
                else []
            )

            can_clear_secret = (
                spec.secret
                and editable
                and (
                    (scope == "personal" and source == "own")
                    or (scope == "admin_default" and source == "admin_default")
                )
            )
            can_reset = (
                not spec.secret
                and scope == "personal"
                and spec.scope == "personal"
                and source == "own"
            )

            rows.append(
                {
                    "key": key,
                    "label": translate(f"settings.{key}", locale),
                    "input_type": _input_type(spec),
                    "value": raw_value,
                    "placeholder": placeholder,
                    "min": spec.min,
                    "max": spec.max,
                    "options": options,
                    "secret": spec.secret,
                    "secret_stored": is_secret_stored,
                    "re_enter": re_enter,
                    "editable": editable,
                    "can_clear_secret": can_clear_secret,
                    "can_reset": can_reset,
                    "is_url": spec.name.endswith("_url"),
                    "model_picker_kind": _MODEL_DISCOVERY_KEYS.get(key),
                    "source": source,
                    "source_label": translate(f"settings.source.{source}", locale),
                }
            )

        picker_info = _STATIC_PROVIDER_PICKERS.get(section)
        provider_picker = (
            {
                "id": f"setting-{section}-provider",
                "label": translate(picker_info[0], locale),
                "value": picker_info[1],
                "option_label": translate(f"settings.provider.{picker_info[1]}", locale),
            }
            if picker_info is not None
            else None
        )

        sections.append(
            {
                "key": section,
                "title": translate(f"settings.section.{section}", locale),
                "rows": rows,
                "editable": section_editable,
                "testable": section in _TESTABLE_SECTIONS,
                "provider_picker": provider_picker,
            }
        )
    return sections


@router.get("/settings")
def settings_page(
    request: Request,
    scope: str = "personal",
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Response:
    if user is None:
        if UserRepository(db, None).count() == 0:
            return RedirectResponse("/setup", status_code=303)
        return RedirectResponse("/login", status_code=303)

    is_admin = user.role == "admin"
    effective_scope = "admin_default" if is_admin and scope == "admin_default" else "personal"
    locale = request_locale(request)
    entries = _effective_entries(user, db, _secrets(request), scope=effective_scope)
    sections = _build_sections(entries, locale, is_admin=is_admin, scope=effective_scope)

    templates: Jinja2Templates = request.app.state.templates
    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        context={
            "sections": sections,
            "is_admin": is_admin,
            "sidebar_projects": ProjectRepository(db, user.id).list(),
            "scope": effective_scope,
            "save_endpoint": (
                "/api/settings/defaults"
                if effective_scope == "admin_default"
                else "/api/settings"
            ),
            "clear_token": CLEAR_TOKEN,
            "masked_token": MASKED,
        },
    )
