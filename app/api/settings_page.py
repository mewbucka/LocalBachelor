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

from app.api.settings import _api_key_status_by_provider, _effective_entries, _secrets
from app.core.auth import get_current_user
from app.core.settings_registry import (
    CLEAR_TOKEN,
    MASKED,
    MASKED_SENTINEL,
    SECTION_ORDER,
    SETTING_SPECS,
    SettingSpec,
    keys_in_section,
)
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import User
from app.providers.registry import get_provider_spec, serialize_provider_registry
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository

router = APIRouter(tags=["settings-page"])

#: Sections that expose a Test Connection button (task 2.6).
_TESTABLE_SECTIONS: frozenset[str] = frozenset({"chat", "embeddings", "search"})

#: Enum keys whose options map to ``settings.provider.<value>`` labels.
_PROVIDER_ENUM_KEYS: frozenset[str] = frozenset({"chat_provider", "embedding_provider"})

#: Keys that render an inline helper hint under their label on ``/settings``.
_SETTING_HINT_KEYS: dict[str, str] = {
    "chat_temperature": "settings.chat_temperature_hint",
    "chat_max_output_tokens": "settings.chat_max_output_tokens_hint",
    "prompt_context_budget": "settings.prompt_context_budget_hint",
    "auto_compact_threshold_pct": "settings.auto_compact_threshold_pct_hint",
    "embedding_batch_size": "settings.embedding_batch_size_hint",
    "embedding_timeout_s": "settings.embedding_timeout_s_hint",
    "retrieval_candidates": "settings.retrieval_candidates_hint",
    "parent_chunk_expansion": "settings.parent_chunk_expansion_hint",
    "show_telemetry_footer": "settings.show_telemetry_footer_hint",
}

#: Threshold above which ``prompt_context_budget`` triggers a high-context warning.
HIGH_CONTEXT_WARNING_THRESHOLD = 262144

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
    if spec.type == "bool":
        return "checkbox"
    if spec.type in ("int", "float"):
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
    chat_provider_id = str(entries["chat_provider"]["value"] or "openai_compatible")
    emb_provider_id = str(entries["embedding_provider"]["value"] or "openai_compatible")
    chat_spec = get_provider_spec(chat_provider_id)
    emb_spec = get_provider_spec(emb_provider_id)

    dynamic_placeholders: dict[str, str] = {
        "chat_base_url": chat_spec.default_base_url or "http://127.0.0.1:8080/v1",
        "chat_model_id": chat_spec.chat_model_placeholder,
        "embedding_base_url": emb_spec.default_base_url or "http://127.0.0.1:8081/v1",
        "embedding_model_id": emb_spec.embedding_model_placeholder,
    }

    sections: list[dict[str, object]] = []
    for section in SECTION_ORDER:
        rows: list[dict[str, object]] = []
        section_editable = False
        section_has_admin_only = False
        for key in keys_in_section(section):
            spec = SETTING_SPECS[key]
            entry = entries[key]
            source = str(entry["source"])
            value = entry["value"]
            re_enter = entry.get("re_enter_required") is True
            editable = is_admin or spec.scope == "personal"
            if spec.scope == "admin_default_only":
                section_has_admin_only = True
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
                placeholder = dynamic_placeholders.get(key, "")

            options = (
                [
                    {
                        "value": opt,
                        "label": translate(
                            (
                                f"settings.provider.{opt}"
                                if spec.name in _PROVIDER_ENUM_KEYS
                                else f"settings.enum.{spec.name}.{opt}"
                            ),
                            locale,
                        ),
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

            hint_key = _SETTING_HINT_KEYS.get(key)
            hint_text = translate(hint_key, locale) if hint_key else None
            show_high_context_warning = (
                key == "prompt_context_budget"
                and isinstance(value, int)
                and not isinstance(value, bool)
                and value > HIGH_CONTEXT_WARNING_THRESHOLD
            )

            rows.append(
                {
                    "key": key,
                    "label": translate(f"settings.{key}", locale),
                    "hint": hint_text,
                    "high_context_warning": key == "prompt_context_budget",
                    "high_context_warning_active": show_high_context_warning,
                    "input_type": _input_type(spec),
                    "setting_type": "secret" if spec.secret else spec.type,
                    "value": raw_value,
                    "checked": bool(value) if spec.type == "bool" else False,
                    "placeholder": placeholder,
                    "min": spec.min,
                    "max": spec.max,
                    "step": spec.step,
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

        sections.append(
            {
                "key": section,
                "title": translate(f"settings.section.{section}", locale),
                "rows": rows,
                "editable": section_editable,
                "has_admin_only": section_has_admin_only,
                "testable": section in _TESTABLE_SECTIONS,
                "notice": (
                    translate("settings.embeddings_reindex_warning", locale)
                    if section == "embeddings"
                    else None
                ),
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
    secrets = _secrets(request)
    entries = _effective_entries(user, db, secrets, scope=effective_scope)
    api_key_status_by_provider = _api_key_status_by_provider(
        user, db, secrets, scope=effective_scope
    )
    sections = _build_sections(entries, locale, is_admin=is_admin, scope=effective_scope)
    provider_registry = serialize_provider_registry(lambda key: translate(key, locale))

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
            "masked_sentinel": MASKED_SENTINEL,
            "api_key_status_by_provider": api_key_status_by_provider,
            "provider_registry": provider_registry,
        },
    )
