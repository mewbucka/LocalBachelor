"""Settings endpoints (architecture sections 3, 4, 5, 6, 12, 13; roadmap 2.1, 2.2, 2.6).

Every key is declared in ``app/core/settings_registry.py`` (the single source
of defaults / types / bounds / scope); this module wires the registry and the
Phase 2 provider adapters to HTTP.

- ``GET /api/settings`` — every registered key with its EFFECTIVE value
  (own -> admin-default -> code-default) and a ``source`` badge. Secret
  keys are masked to ``***``; an unset secret reads as ``null``; an
  undecryptable secret reads as ``null`` plus ``"re_enter_required": true``.
- ``PUT /api/settings`` — partial merge of the provided keys into the caller's
  personal namespace (and admin-default namespace for ``admin_default_only``
  keys, admins only). Respects task 2.2 secret write semantics (``""`` /
  ``***`` keep, ``__clear__`` delete, else Fernet-encrypt).
- ``DELETE /api/settings/{key}`` — removes the caller's personal override for
  a ``personal`` key so it falls back to admin-default / code-default.
- ``GET /api/settings/defaults`` / ``PUT /api/settings/defaults`` — admin-only
  management of the shared admin-default namespace (``owner_id IS NULL``)
  for all registered keys (including provider defaults inherited by users).
- ``POST /api/settings/test/{kind}`` — probes ``chat``, ``embeddings``, or
  ``search`` using that provider's ``test_connection()``, accepting optional
  unsaved form overrides while respecting secret keep/clear semantics and
  per-user -> admin-default fallback. Never echoes or persists plaintext keys.

CSRF (architecture section 13): all mutating routes (PUT/POST/DELETE) are
protected by the deny-by-default double-submit middleware in ``app/main.py``.
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.core.secrets import SecretsBox
from app.core.settings_registry import (
    CLEAR_TOKEN,
    MASKED,
    PROVIDER_SECRET_SPECS,
    SETTING_SPECS,
    SettingValidationError,
    check_cross_fields,
    is_keep_secret_value,
    keys_in_section,
    resolve_effective_value,
    validate_payload,
)
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import User
from app.providers.common import (
    ConnectionStatus,
    ModelCatalogProvider,
    ModelListResult,
    normalize_base_url,
)
from app.providers.factory import (
    build_chat_provider,
    build_embedding_provider,
    build_search_provider,
)
from app.providers.registry import (
    CHAT_PROVIDER_IDS,
    EMBEDDING_PROVIDER_IDS,
    serialize_provider_registry,
)
from app.repositories.settings import (
    SettingsRepository,
    resolve_effective_provider_id,
    resolve_effective_provider_secret,
    resolve_effective_provider_secret_state,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])

#: Registry validation code -> the localized 422 catalog key.
_ERROR_KEYS: dict[str, str] = {
    "unknown_key": "settings.unknown_key",
    "invalid_value": "settings.invalid_value",
    "cross_field": "settings.invalid_cross_field",
}

#: Provider sections that expose a Test Connection probe (task 2.6).
_TESTABLE_PROVIDERS: frozenset[str] = frozenset({"chat", "embeddings", "search"})

#: Provider sections that expose a model catalog listing endpoint.
_MODEL_LIST_PROVIDERS: frozenset[str] = frozenset({"chat", "embeddings"})

#: URL setting keys automatically normalized (auto-prepending ``http://`` when schemeless).
_URL_SETTING_KEYS: frozenset[str] = frozenset(
    {"chat_base_url", "embedding_base_url", "searxng_url"}
)

#: Machine-readable provider test error code -> localized catalog key.
_TEST_ERROR_KEYS: dict[str, str] = {
    "not_configured": "settings.test.error.not_configured",
    "timeout": "settings.test.error.timeout",
    "connection_error": "settings.test.error.connection_error",
    "auth_error": "settings.test.error.auth_error",
    "model_not_found": "settings.test.error.model_not_found",
    "dim_mismatch": "settings.test.error.dim_mismatch",
    "blocked": "settings.test.error.blocked",
    "rate_limited": "settings.test.error.rate_limited",
    "http_error": "settings.test.error.http_error",
    "invalid_response": "settings.test.error.invalid_response",
    "provider_error": "settings.test.error.provider_error",
}


def _secrets(request: Request) -> SecretsBox:
    """The app's SecretsBox (derived from ``settings_key``, task 2.2)."""
    return request.app.state.secrets


def _provider_transport(request: Request) -> httpx.AsyncBaseTransport | None:
    """Optional injected transport for provider HTTP tests (None in production)."""
    transport = getattr(request.app.state, "provider_transport", None)
    return transport if isinstance(transport, httpx.AsyncBaseTransport) else None


def _api_key_status_by_provider(
    user: User,
    db: Session,
    secrets: SecretsBox,
    *,
    scope: str = "personal",
) -> dict[str, dict[str, dict[str, object]]]:
    """Secret-safe per-provider API key metadata (never returns plaintext keys)."""
    own_repo = (
        SettingsRepository(db, user.id, actor=user, secrets=secrets)
        if scope == "personal"
        else None
    )
    admin_repo = SettingsRepository(db, None, actor=user, secrets=secrets)

    def _bucket(base_key: str, provider_ids: tuple[str, ...]) -> dict[str, dict[str, object]]:
        bucket: dict[str, dict[str, object]] = {}
        for pid in provider_ids:
            state, source = resolve_effective_provider_secret_state(
                base_key, pid, own_repo, admin_repo
            )
            bucket[pid] = {
                "has_key": state == "stored",
                "scope": source,
                "re_enter_required": state == "undecryptable",
            }
        return bucket

    return {
        "chat": _bucket("chat_api_key", CHAT_PROVIDER_IDS),
        "embed": _bucket("embedding_api_key", EMBEDDING_PROVIDER_IDS),
    }


def _effective_entries(
    user: User,
    db: Session,
    secrets: SecretsBox,
    *,
    scope: str = "personal",
) -> dict[str, dict[str, object]]:
    """Every registered key with its effective value and source badge.

    When ``scope == "admin_default"``, only the shared admin-default namespace
    and code defaults are consulted (used by admins editing shared defaults).
    Secret keys are ALWAYS masked on this surface and resolved for the active
    provider.
    """
    own_repo = (
        SettingsRepository(db, user.id, actor=user, secrets=secrets)
        if scope == "personal"
        else None
    )
    admin_repo = SettingsRepository(db, None, actor=user, secrets=secrets)
    active_providers = {
        base_key: resolve_effective_provider_id(base_key, own_repo, admin_repo)
        for base_key in PROVIDER_SECRET_SPECS
    }
    entries: dict[str, dict[str, object]] = {}
    for key, spec in SETTING_SPECS.items():
        if spec.secret:
            provider_id = active_providers[key]
            state, source = resolve_effective_provider_secret_state(
                key, provider_id, own_repo, admin_repo
            )
            entry: dict[str, object] = {
                "value": MASKED if state == "stored" else None,
                "source": source,
            }
            if state == "undecryptable":
                entry["re_enter_required"] = True
            entries[key] = entry
            continue
        own = own_repo.get(key) if own_repo is not None and spec.scope == "personal" else None
        value, source = resolve_effective_value(spec, own, admin_repo.get(key))
        entries[key] = {"value": value, "source": source}
    return entries


def _check_chunk_cross_field(
    user: User, db: Session, validated: dict[str, object]
) -> None:
    """Re-check overlap<target using effective values."""
    admin_repo = SettingsRepository(db, None, actor=user)
    target = validated.get("chunk_target_tokens")
    if target is None:
        target, _ = resolve_effective_value(
            SETTING_SPECS["chunk_target_tokens"],
            None,
            admin_repo.get("chunk_target_tokens"),
        )
    overlap = validated.get("chunk_overlap_tokens")
    if overlap is None:
        overlap, _ = resolve_effective_value(
            SETTING_SPECS["chunk_overlap_tokens"],
            None,
            admin_repo.get("chunk_overlap_tokens"),
        )
    check_cross_fields(target, overlap)


_PROVIDER_KEY_TO_SECRET: dict[str, str] = {
    provider_key: secret_key
    for secret_key, (provider_key, _) in PROVIDER_SECRET_SPECS.items()
}


def _apply_updates(
    validated: dict[str, object],
    *,
    user: User,
    db: Session,
    box: SecretsBox,
    locale: str,
    target_admin_defaults: bool,
    provider_override: str | None = None,
) -> dict[str, object]:
    """Persist validated settings updates with per-provider encrypted secret semantics."""
    own_repo = (
        None
        if target_admin_defaults
        else SettingsRepository(db, user.id, actor=user, secrets=box)
    )
    admin_repo = SettingsRepository(db, None, actor=user, secrets=box)

    # Snapshot each provider section's effective provider BEFORE applying updates
    # so any legacy single-row API key is migrated to its previous provider first.
    old_active_providers: dict[str, str] = {
        secret_key: resolve_effective_provider_id(secret_key, own_repo, admin_repo)
        for secret_key in PROVIDER_SECRET_SPECS
    }

    target_providers: dict[str, str] = {}
    for secret_key, (provider_key, valid_providers) in PROVIDER_SECRET_SPECS.items():
        if provider_key in validated:
            target_providers[secret_key] = str(validated[provider_key])
        elif secret_key in validated and provider_override is not None:
            if provider_override not in valid_providers:
                raise HTTPException(422, detail=translate("settings.invalid_value", locale))
            target_providers[secret_key] = provider_override
        else:
            target_providers[secret_key] = old_active_providers[secret_key]

    response: dict[str, object] = {}

    # 1. Apply non-secret updates first (including provider switches).
    for key, value in validated.items():
        spec = SETTING_SPECS[key]
        if spec.secret:
            continue
        repo = (
            admin_repo
            if target_admin_defaults or spec.scope == "admin_default_only"
            else own_repo
        )
        assert repo is not None
        if key in _PROVIDER_KEY_TO_SECRET:
            secret_key = _PROVIDER_KEY_TO_SECRET[key]
            old_p = old_active_providers[secret_key]
            new_p = str(value)
            if old_p != new_p:
                repo.migrate_legacy_secret(secret_key, old_p)
            if not repo.set(key, new_p):
                raise HTTPException(500, detail=translate("error.internal", locale))
            if old_p != new_p:
                repo.sync_legacy_secret_for_provider(secret_key, new_p)
            response[key] = new_p
            continue
        stored_value = (
            normalize_base_url(value)
            if key in _URL_SETTING_KEYS and isinstance(value, str)
            else value
        )
        if not repo.set(key, stored_value):
            raise HTTPException(500, detail=translate("error.internal", locale))
        response[key] = stored_value

    # 2. Apply secret updates per provider (keep / clear / encrypt).
    for key, value in validated.items():
        spec = SETTING_SPECS[key]
        if not spec.secret:
            continue
        repo = admin_repo if target_admin_defaults else own_repo
        assert repo is not None
        target_p = target_providers[key]
        active_p = resolve_effective_provider_id(key, own_repo, admin_repo)
        is_active = target_p == active_p

        if value == CLEAR_TOKEN:
            repo.delete_provider_secret(key, target_p, clear_legacy=is_active)
            response[key] = None
            continue
        if is_keep_secret_value(value):
            state, _ = resolve_effective_provider_secret_state(
                key, target_p, own_repo, admin_repo
            )
            response[key] = MASKED if state == "stored" else None
            continue
        if not repo.set_provider_secret(key, target_p, str(value), sync_legacy=is_active):
            raise HTTPException(500, detail=translate("error.internal", locale))
        response[key] = MASKED

    return response


def _resolve_secret_for_provider(
    key: str,
    provider_id: str,
    override: object | None,
    own_repo: SettingsRepository | None,
    admin_repo: SettingsRepository,
) -> str:
    """Resolve a decrypted secret for an in-flight provider test (never echoed)."""
    if isinstance(override, str):
        if override == CLEAR_TOKEN:
            return ""
        if not is_keep_secret_value(override):
            return override
    return resolve_effective_provider_secret(key, provider_id, own_repo, admin_repo)


def _resolve_provider_config(
    kind: str,
    overrides: dict[str, object],
    *,
    user: User,
    db: Session,
    box: SecretsBox,
    scope: str,
) -> dict[str, object]:
    """Combine unsaved form overrides with effective DB settings for testing."""
    own_repo = (
        SettingsRepository(db, user.id, actor=user, secrets=box)
        if scope == "personal"
        else None
    )
    admin_repo = SettingsRepository(db, None, actor=user, secrets=box)

    resolved: dict[str, object] = {}
    secret_keys: list[str] = []
    for key in keys_in_section(kind):
        spec = SETTING_SPECS[key]
        if spec.secret:
            secret_keys.append(key)
            continue
        if key in overrides:
            raw_val = overrides[key]
            resolved[key] = (
                normalize_base_url(raw_val)
                if key in _URL_SETTING_KEYS and isinstance(raw_val, str)
                else raw_val
            )
            continue
        own = own_repo.get(key) if own_repo is not None and spec.scope == "personal" else None
        value, _ = resolve_effective_value(spec, own, admin_repo.get(key))
        resolved[key] = (
            normalize_base_url(value)
            if key in _URL_SETTING_KEYS and isinstance(value, str)
            else value
        )

    for key in secret_keys:
        provider_key, _ = PROVIDER_SECRET_SPECS[key]
        provider_id = str(resolved.get(provider_key) or SETTING_SPECS[provider_key].default)
        resolved[key] = _resolve_secret_for_provider(
            key, provider_id, overrides.get(key), own_repo, admin_repo
        )
    return resolved


def _localize_test_status(kind: str, status: ConnectionStatus, locale: str) -> dict[str, object]:
    if status.ok:
        message = translate("settings.test.ok", locale)
    else:
        error_key = _TEST_ERROR_KEYS.get(status.error or "", "settings.test.failed")
        message = translate(error_key, locale)
    return {
        "ok": status.ok,
        "provider": kind,
        "error": status.error,
        "message": message,
        "detail": status.detail,
        "model_id": status.model_id,
        "version": status.version,
        "dim": status.dim,
        "models": list(status.models),
    }


@router.get("")
def get_settings(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Every registered key with its effective value, source badge, and per-provider key status."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    secrets = _secrets(request)
    entries: dict[str, object] = dict(_effective_entries(user, db, secrets))
    entries["api_key_status_by_provider"] = _api_key_status_by_provider(user, db, secrets)
    return entries


@router.put("")
def update_settings(
    body: dict[str, object],
    request: Request,
    provider: str | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Merge the provided keys into the caller's rows (registry-validated)."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if not body:
        raise HTTPException(422, detail=translate("settings.no_settings", locale))

    try:
        validated = validate_payload(body)
        if "chunk_target_tokens" in validated or "chunk_overlap_tokens" in validated:
            _check_chunk_cross_field(user, db, validated)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    for key in validated:
        if SETTING_SPECS[key].scope == "admin_default_only" and user.role != "admin":
            raise HTTPException(403, detail=translate("settings.forbidden", locale))

    return _apply_updates(
        validated,
        user=user,
        db=db,
        box=_secrets(request),
        locale=locale,
        target_admin_defaults=False,
        provider_override=provider,
    )


@router.get("/providers")
def get_provider_registry(
    request: Request,
    user: User | None = Depends(get_current_user),
) -> dict[str, list[dict[str, object]]]:
    """Return the centralized chat & embedding provider registry localized for the user."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    return serialize_provider_registry(lambda key: translate(key, locale))


@router.get("/defaults")
def get_admin_defaults(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Every registered key's shared admin-default value (admins only)."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if user.role != "admin":
        raise HTTPException(403, detail=translate("settings.forbidden", locale))
    secrets = _secrets(request)
    entries: dict[str, object] = dict(
        _effective_entries(user, db, secrets, scope="admin_default")
    )
    entries["api_key_status_by_provider"] = _api_key_status_by_provider(
        user, db, secrets, scope="admin_default"
    )
    return entries


@router.put("/defaults")
def update_admin_defaults(
    body: dict[str, object],
    request: Request,
    provider: str | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Update shared admin-default rows for any registered key (admins only)."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if user.role != "admin":
        raise HTTPException(403, detail=translate("settings.forbidden", locale))
    if not body:
        raise HTTPException(422, detail=translate("settings.no_settings", locale))

    try:
        validated = validate_payload(body)
        if "chunk_target_tokens" in validated or "chunk_overlap_tokens" in validated:
            _check_chunk_cross_field(user, db, validated)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    return _apply_updates(
        validated,
        user=user,
        db=db,
        box=_secrets(request),
        locale=locale,
        target_admin_defaults=True,
        provider_override=provider,
    )


@router.delete("/{key}")
def reset_personal_setting(
    key: str,
    request: Request,
    provider: str | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Remove the caller's personal override so the key falls back to default."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    spec = SETTING_SPECS.get(key)
    if spec is None:
        raise HTTPException(422, detail=translate("settings.unknown_key", locale))
    if spec.scope != "personal":
        raise HTTPException(403, detail=translate("settings.forbidden", locale))

    box = _secrets(request)
    own_repo = SettingsRepository(db, user.id, actor=user, secrets=box)
    admin_repo = SettingsRepository(db, None, actor=user, secrets=box)
    if key in PROVIDER_SECRET_SPECS:
        _, valid_providers = PROVIDER_SECRET_SPECS[key]
        active_p = resolve_effective_provider_id(key, own_repo, admin_repo)
        if provider is not None:
            if provider not in valid_providers:
                raise HTTPException(422, detail=translate("settings.invalid_value", locale))
            target_p = provider
        else:
            target_p = active_p
        own_repo.delete_provider_secret(key, target_p, clear_legacy=(target_p == active_p))
    elif key in _PROVIDER_KEY_TO_SECRET:
        secret_key = _PROVIDER_KEY_TO_SECRET[key]
        old_p = resolve_effective_provider_id(secret_key, own_repo, admin_repo)
        own_repo.migrate_legacy_secret(secret_key, old_p)
        own_repo.delete(key)
        new_p = resolve_effective_provider_id(secret_key, own_repo, admin_repo)
        own_repo.sync_legacy_secret_for_provider(secret_key, new_p)
    else:
        own_repo.delete(key)
    effective = _effective_entries(user, db, box)[key]
    return {"key": key, **effective}


@router.post("/test/{kind}")
async def test_provider_connection(
    kind: str,
    request: Request,
    body: dict[str, object] | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Run ``test_connection()`` for ``chat``, ``embeddings``, or ``search``."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if kind not in _TESTABLE_PROVIDERS:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    payload = dict(body) if body else {}
    scope_raw = payload.pop("scope", "personal")
    if scope_raw not in ("personal", "admin_default"):
        raise HTTPException(422, detail=translate("settings.invalid_value", locale))
    scope = str(scope_raw)
    if scope == "admin_default" and user.role != "admin":
        raise HTTPException(403, detail=translate("settings.forbidden", locale))

    allowed_keys = set(keys_in_section(kind))
    for key in payload:
        if key not in allowed_keys:
            raise HTTPException(422, detail=translate("settings.unknown_key", locale))

    try:
        validated = validate_payload(payload)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    config = _resolve_provider_config(
        kind,
        validated,
        user=user,
        db=db,
        box=_secrets(request),
        scope=scope,
    )
    transport = _provider_transport(request)

    if kind == "chat":
        status = await build_chat_provider(config, transport=transport).test_connection()
    elif kind == "embeddings":
        status = await build_embedding_provider(config, transport=transport).test_connection()
    else:
        status = await build_search_provider(config, transport=transport).test_connection()

    return _localize_test_status(kind, status, locale)


@router.post("/models/{kind}")
async def list_provider_models(
    kind: str,
    request: Request,
    body: dict[str, object] | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Fetch available models for ``chat`` or ``embeddings`` using current form values."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if kind not in _MODEL_LIST_PROVIDERS:
        raise HTTPException(404, detail=translate("error.not_found", locale))

    payload = dict(body) if body else {}
    scope_raw = payload.pop("scope", "personal")
    if scope_raw not in ("personal", "admin_default"):
        raise HTTPException(422, detail=translate("settings.invalid_value", locale))
    scope = str(scope_raw)
    if scope == "admin_default" and user.role != "admin":
        raise HTTPException(403, detail=translate("settings.forbidden", locale))

    allowed_keys = set(keys_in_section(kind))
    for key in payload:
        if key not in allowed_keys:
            raise HTTPException(422, detail=translate("settings.unknown_key", locale))

    try:
        validated = validate_payload(payload)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    config = _resolve_provider_config(
        kind,
        validated,
        user=user,
        db=db,
        box=_secrets(request),
        scope=scope,
    )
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
