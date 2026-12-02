"""First-run 3-step Setup Wizard page & pre-setup provider probe endpoints.

``GET /setup`` renders the Ink-styled 3-step wizard while the instance has 0 users:
  - Step 1: Language, Theme & Admin Account (username + password >= 8 chars)
  - Step 2: Chat Model (skippable; provider selector, Models picker, Test button)
  - Step 3: Embedding Model & Context Budget (skippable; Models picker, Test button)

``POST /setup`` creates the first (admin) account, stores any configured Step 2/3
settings as Admin Defaults (Fernet-encrypted for API keys), signs the admin in,
rotates the CSRF token, and 303-redirects to ``/``.

``POST /api/setup/models/{kind}`` and ``POST /api/setup/test/{kind}`` allow live
model discovery and connection testing inside Steps 2–3 strictly BEFORE setup
completes (409 Conflict once ANY user exists; double-submit CSRF-checked).
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.api.settings import _ERROR_KEYS, _TEST_ERROR_KEYS, _URL_SETTING_KEYS, _localize_test_status
from app.core.auth import SessionManager, is_secure_request
from app.core.csrf import CSRF_HEADER
from app.core.passwords import check_password_policy
from app.core.settings_registry import (
    SETTING_SPECS,
    SettingValidationError,
    keys_in_section,
    validate_payload,
    validate_value,
)
from app.core.theme import SUPPORTED_THEMES
from app.db.session import get_db
from app.i18n import SUPPORTED_LOCALES, request_locale, translate
from app.providers.common import ModelCatalogProvider, ModelListResult, normalize_base_url
from app.providers.factory import build_chat_provider, build_embedding_provider
from app.providers.registry import (
    CHAT_PROVIDER_IDS,
    EMBEDDING_PROVIDER_IDS,
    get_provider_spec,
    serialize_provider_registry,
)
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository

router = APIRouter(tags=["setup"])

_SETUP_PROVIDER_KINDS: frozenset[str] = frozenset({"chat", "embeddings"})


def _session_manager(request: Request) -> SessionManager:
    return request.app.state.session_store


def _provider_transport(request: Request) -> httpx.AsyncBaseTransport | None:
    transport = getattr(request.app.state, "provider_transport", None)
    return transport if isinstance(transport, httpx.AsyncBaseTransport) else None


def _require_pre_setup_and_csrf(request: Request, db: Session) -> str:
    """Enforce pre-setup lock (409) and double-submit CSRF header (403)."""
    locale = request_locale(request)
    if UserRepository(db, None).count() > 0:
        raise HTTPException(409, detail=translate("auth.setup_completed", locale))
    csrf_store = request.app.state.csrf_store
    header_token = request.headers.get(CSRF_HEADER)
    if not csrf_store.validate_double_submit(request, header_token):
        raise HTTPException(403, detail=translate("auth.csrf_invalid", locale))
    return locale


def _build_pre_setup_provider_config(
    kind: str,
    body: dict[str, object] | None,
    locale: str,
) -> dict[str, object]:
    payload = dict(body) if body else {}
    allowed_keys = set(keys_in_section(kind))
    for key in payload:
        if key not in allowed_keys:
            raise HTTPException(422, detail=translate("settings.unknown_key", locale))
    try:
        validated = validate_payload(payload)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    config: dict[str, object] = {}
    for key in keys_in_section(kind):
        spec = SETTING_SPECS[key]
        raw_val = validated.get(key, spec.default)
        if key in _URL_SETTING_KEYS and isinstance(raw_val, str):
            config[key] = normalize_base_url(raw_val)
        else:
            config[key] = raw_val
    return config


def _render(
    request: Request,
    *,
    username: str = "",
    lang: str | None = None,
    theme: str | None = None,
    error: str | None = None,
    status_code: int = 200,
) -> HTMLResponse:
    """Render the 3-step wizard in the request's locale."""
    locale = request_locale(request)
    selected_lang = lang if lang in SUPPORTED_LOCALES else locale
    current_theme = (
        theme
        if theme in SUPPORTED_THEMES
        else getattr(request.state, "theme", "light")
    )
    provider_registry = serialize_provider_registry(lambda key: translate(key, locale))
    chat_providers = [
        {"id": pid, "label": translate(f"settings.provider.{pid}", locale)}
        for pid in CHAT_PROVIDER_IDS
    ]
    embedding_providers = [
        {"id": pid, "label": translate(f"settings.provider.{pid}", locale)}
        for pid in EMBEDDING_PROVIDER_IDS
    ]
    default_budget = SETTING_SPECS["prompt_context_budget"].default

    context: dict[str, object] = {
        "username": username,
        "lang": selected_lang,
        "theme": current_theme,
        "chat_providers": chat_providers,
        "embedding_providers": embedding_providers,
        "provider_registry": provider_registry,
        "default_context_budget": default_budget,
        "budget_min": SETTING_SPECS["prompt_context_budget"].min,
        "budget_max": SETTING_SPECS["prompt_context_budget"].max,
    }
    if error is not None:
        context["error"] = error
    templates: Jinja2Templates = request.app.state.templates
    response = templates.TemplateResponse(request=request, name="setup.html", context=context)
    response.status_code = status_code
    return response


@router.get("/setup")
def setup_page(request: Request, db: Session = Depends(get_db)) -> Response:
    """3-step wizard page while the instance has no users; 303 to ``/`` after setup."""
    if UserRepository(db, None).count() > 0:
        return RedirectResponse("/", status_code=303)
    return _render(request)


@router.post("/api/setup/models/{kind}")
async def setup_list_models(
    kind: str,
    request: Request,
    body: dict[str, object] | None = None,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Pre-setup model catalog discovery for Steps 2 & 3 (409 after setup)."""
    locale = _require_pre_setup_and_csrf(request, db)
    if kind not in _SETUP_PROVIDER_KINDS:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    config = _build_pre_setup_provider_config(kind, body, locale)
    transport = _provider_transport(request)
    provider: object = (
        build_chat_provider(config, transport=transport)
        if kind == "chat"
        else build_embedding_provider(config, transport=transport)
    )
    provider_id = str(
        config.get("chat_provider" if kind == "chat" else "embedding_provider")
        or "openai_compatible"
    )
    if isinstance(provider, ModelCatalogProvider):
        result = await provider.list_models()
    else:
        result = ModelListResult(ok=False, error="provider_error", detail="Listing unsupported")

    if result.ok:
        message = translate("settings.models_found", locale)
    else:
        error_key = _TEST_ERROR_KEYS.get(result.error or "", "settings.test.failed")
        message = translate(error_key, locale)

    return {
        "ok": result.ok,
        "kind": kind,
        "provider": provider_id,
        "models": [item.to_dict() for item in result.models],
        "is_fallback": result.is_fallback,
        "error": result.error,
        "message": message,
        "detail": result.detail,
    }


@router.post("/api/setup/test/{kind}")
async def setup_test_provider(
    kind: str,
    request: Request,
    body: dict[str, object] | None = None,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Pre-setup provider connection test for Steps 2 & 3 (409 after setup)."""
    locale = _require_pre_setup_and_csrf(request, db)
    if kind not in _SETUP_PROVIDER_KINDS:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    config = _build_pre_setup_provider_config(kind, body, locale)
    transport = _provider_transport(request)
    if kind == "chat":
        status = await build_chat_provider(config, transport=transport).test_connection()
    else:
        status = await build_embedding_provider(config, transport=transport).test_connection()
    return _localize_test_status(kind, status, locale)


@router.post("/setup")
def setup_submit(
    request: Request,
    db: Session = Depends(get_db),
    manager: SessionManager = Depends(_session_manager),
    username: str = Form(""),
    password: str = Form(""),
    lang: str = Form("en"),
    theme: str = Form(""),
    skip_chat: str = Form(""),
    chat_provider: str = Form(""),
    chat_base_url: str = Form(""),
    chat_model_id: str = Form(""),
    chat_api_key: str = Form(""),
    skip_embeddings: str = Form(""),
    embedding_provider: str = Form(""),
    embedding_base_url: str = Form(""),
    embedding_model_id: str = Form(""),
    embedding_api_key: str = Form(""),
    prompt_context_budget: str = Form(""),
) -> Response:
    """Create the admin account, save optional Step 2/3 Admin Defaults, and sign in."""
    repo = UserRepository(db, None)
    if repo.count() > 0:
        return RedirectResponse("/", status_code=303)

    username = username.strip()
    if not 1 <= len(username) <= 64:
        return _render(
            request, username=username, lang=lang, theme=theme, error="username", status_code=400
        )
    try:
        check_password_policy(password)
    except ValueError:
        return _render(
            request,
            username=username,
            lang=lang,
            theme=theme,
            error="password_too_short",
            status_code=400,
        )
    if lang not in SUPPORTED_LOCALES:
        lang = "en"

    try:
        user = repo.create(username, password, role="admin", lang=lang)
    except ValueError:
        if repo.count() > 0:
            return RedirectResponse("/", status_code=303)
        return _render(
            request,
            username=username,
            lang=lang,
            theme=theme,
            error="username_taken",
            status_code=400,
        )

    # Save configured Step 1/2/3 choices into Admin Defaults (Fernet-encrypted for API keys).
    admin_settings = SettingsRepository(db, None, actor=user, secrets=request.app.state.secrets)

    if theme in SUPPORTED_THEMES:
        admin_settings.set("theme", theme)

    if skip_chat != "1":
        c_url = chat_base_url.strip()
        c_model = chat_model_id.strip()
        c_key = chat_api_key.strip()
        c_prov = chat_provider.strip()
        has_chat_config = bool(c_url or c_model or c_key)
        if has_chat_config:
            effective_c_prov = c_prov if c_prov in CHAT_PROVIDER_IDS else "openai_compatible"
            if c_prov in CHAT_PROVIDER_IDS:
                admin_settings.set("chat_provider", c_prov)
                spec = get_provider_spec(c_prov)
                resolved_url = normalize_base_url(c_url or spec.default_base_url)
            else:
                resolved_url = normalize_base_url(c_url)
            if resolved_url:
                admin_settings.set("chat_base_url", resolved_url)
            if c_model:
                admin_settings.set("chat_model_id", c_model)
            if c_key:
                admin_settings.set_provider_secret("chat_api_key", effective_c_prov, c_key)

    if skip_embeddings != "1":
        e_url = embedding_base_url.strip()
        e_model = embedding_model_id.strip()
        e_key = embedding_api_key.strip()
        e_prov = embedding_provider.strip()
        has_emb_config = bool(e_url or e_model or e_key)
        if has_emb_config:
            effective_e_prov = e_prov if e_prov in EMBEDDING_PROVIDER_IDS else "openai_compatible"
            if e_prov in EMBEDDING_PROVIDER_IDS:
                admin_settings.set("embedding_provider", e_prov)
                spec = get_provider_spec(e_prov)
                resolved_url = normalize_base_url(e_url or spec.default_base_url)
            else:
                resolved_url = normalize_base_url(e_url)
            if resolved_url:
                admin_settings.set("embedding_base_url", resolved_url)
            if e_model:
                admin_settings.set("embedding_model_id", e_model)
            if e_key:
                admin_settings.set_provider_secret("embedding_api_key", effective_e_prov, e_key)

    raw_budget = prompt_context_budget.strip()
    if raw_budget:
        try:
            parsed_budget = int(raw_budget)
            validated_budget = validate_value(
                SETTING_SPECS["prompt_context_budget"], parsed_budget
            )
            admin_settings.set("prompt_context_budget", validated_budget)
        except (ValueError, SettingValidationError):
            pass

    db.commit()

    redirect = RedirectResponse("/", status_code=303)
    manager.set_cookie(redirect, user.id, secure=is_secure_request(request))
    request.state.csrf_cookie_token = request.app.state.csrf_store.new_token()
    return redirect
