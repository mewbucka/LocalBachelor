"""Settings endpoint (architecture sections 3, 6, 12, 13; roadmap 2.1, 2.2).

Generalized from the task-1.4 theme-only subset to the full typed settings
surface. Every key is declared in ``app/core/settings_registry.py`` (the
single source of defaults / types / bounds / scope); this module only wires
the registry to HTTP.

- ``GET /api/settings`` — every registered key with its EFFECTIVE value
  (own -> admin-default -> code-default) and a ``source`` badge. Secret
  keys are masked to ``***``; an unset secret reads as ``null``; a secret
  that is stored but does not decrypt (``settings_key`` lost or rotated,
  task 2.2) reads as ``null`` plus ``"re_enter_required": true`` (the
  localized re-enter prompt the settings page shows). The ciphertext is
  never served, and a bad key degrades to "not set", never a crash.
  Session-only (401 for anonymous callers).
- ``PUT /api/settings`` — partial merge of the provided keys. Personal keys
  write to the caller's own namespace; admin-default-only keys write to the
  shared admin-default namespace and are admins-only (a non-admin gets 403).
  Every key is registry-validated: an unknown key, a bad type, an
  out-of-bounds value, or a chunk overlap that does not stay below the
  target is a localized 422. Secret keys follow the task-2.2 write
  semantics: a value of ``""`` (empty field) or the ``***`` mask returned
  by GET KEEPS the stored key (an empty field must never wipe it), the
  ``__clear__`` token deletes it, and any other value is Fernet-encrypted
  with the app's ``SecretsBox`` (derived from ``settings_key``) before it
  reaches the table. The response echoes only the keys the caller sent,
  secrets masked. The task-1.4 theme behavior (``{"theme": "dark"}`` -> the
  new value, persisted to the caller's own row) is preserved.

CSRF (architecture section 13): PUT is a mutating JSON route and is
protected by the double-submit middleware in ``app/main.py`` (it is NOT on
the exemption list). Both routes respect the schema preflight degraded
mode: the outermost guard in ``app/main.py`` returns 503 before migrations
when the DB schema is degraded, so they never run against an unknown schema.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.auth import get_current_user
from app.core.secrets import SecretsBox
from app.core.settings_registry import (
    CLEAR_TOKEN,
    MASKED,
    SETTING_SPECS,
    SettingSpec,
    SettingValidationError,
    check_cross_fields,
    resolve_effective_value,
    validate_payload,
)
from app.db.session import get_db
from app.i18n import request_locale, translate
from app.models import User
from app.repositories.settings import SecretState, SettingsRepository

router = APIRouter(prefix="/api/settings", tags=["settings"])

#: Registry validation code -> the localized 422 catalog key.
_ERROR_KEYS: dict[str, str] = {
    "unknown_key": "settings.unknown_key",
    "invalid_value": "settings.invalid_value",
    "cross_field": "settings.invalid_cross_field",
}


def _secrets(request: Request) -> SecretsBox:
    """The app's SecretsBox (derived from ``settings_key``, task 2.2)."""
    return request.app.state.secrets


def _effective_secret_state(
    spec: SettingSpec, own_repo: SettingsRepository, admin_repo: SettingsRepository
) -> tuple[SecretState, str]:
    """A secret key's effective at-rest state and its source badge (2.2).

    ``personal`` consults the caller's own row first (any state other than
    ``absent`` wins); then the shared admin-default row; otherwise
    ``(absent, "code_default")``.
    """
    if spec.scope == "personal":
        state = own_repo.secret_state(spec.name)
        if state != "absent":
            return state, "own"
    state = admin_repo.secret_state(spec.name)
    if state != "absent":
        return state, "admin_default"
    return "absent", "code_default"


def _effective_entries(
    user: User, db: Session, secrets: SecretsBox
) -> dict[str, dict[str, object]]:
    """Every registered key with its effective value and source badge.

    Secret keys are ALWAYS masked on this surface (the JSON endpoint and
    the ``/settings`` page share it): a stored-and-usable key reads as
    ``***``; an unset one as ``null``; a stored-but-undecryptable one
    (lost/rotated ``settings_key``, task 2.2) as ``null`` plus
    ``"re_enter_required": true``. ``own`` is the caller's personal row
    (consulted for personal keys only); the shared admin-default row is
    the fallback.
    """
    own_repo = SettingsRepository(db, user.id, actor=user, secrets=secrets)
    admin_repo = SettingsRepository(db, None, actor=user, secrets=secrets)
    entries: dict[str, dict[str, object]] = {}
    for key, spec in SETTING_SPECS.items():
        if spec.secret:
            state, source = _effective_secret_state(spec, own_repo, admin_repo)
            entry: dict[str, object] = {
                "value": MASKED if state == "stored" else None,
                "source": source,
            }
            if state == "undecryptable":
                entry["re_enter_required"] = True
            entries[key] = entry
            continue
        own = own_repo.get(key) if spec.scope == "personal" else None
        value, source = resolve_effective_value(spec, own, admin_repo.get(key))
        entries[key] = {"value": value, "source": source}
    return entries


def _check_chunk_cross_field(
    user: User, db: Session, validated: dict[str, object]
) -> None:
    """Re-check overlap<target using effective values.

    A partial payload may touch only one of the two chunk keys, so the other
    is resolved to its current effective value (both are admin-default-only,
    so both resolve over the shared admin-default row, then the code
    default) before the relationship is checked.
    """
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


@router.get("")
def get_settings(
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, dict[str, object]]:
    """Every registered key with its effective value and source badge."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    return _effective_entries(user, db, _secrets(request))


@router.put("")
def update_settings(
    body: dict[str, object],
    request: Request,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> dict[str, object]:
    """Merge the provided keys into the caller's rows (registry-validated)."""
    locale = request_locale(request)
    if user is None:
        raise HTTPException(401, detail=translate("auth.not_signed_in", locale))
    if not body:
        raise HTTPException(422, detail=translate("settings.no_settings", locale))

    # Registry validation: unknown keys / bad type / out of bounds, then the
    # chunk overlap<target cross-field rule against the effective values.
    try:
        validated = validate_payload(body)
        if "chunk_target_tokens" in validated or "chunk_overlap_tokens" in validated:
            _check_chunk_cross_field(user, db, validated)
    except SettingValidationError as exc:
        raise HTTPException(422, detail=translate(_ERROR_KEYS[exc.code], locale)) from None

    # Scope enforcement: admin-default-only keys are writable by admins only.
    for key in validated:
        if SETTING_SPECS[key].scope == "admin_default_only" and user.role != "admin":
            raise HTTPException(403, detail=translate("settings.forbidden", locale))

    box = _secrets(request)
    own_repo = SettingsRepository(db, user.id, actor=user, secrets=box)
    admin_repo = SettingsRepository(db, None, actor=user, secrets=box)

    # Write each key into its namespace; echo only the keys the caller
    # sent, secrets masked. Task 2.2 secret write semantics: "" or the
    # mask KEEPs the stored key, the CLEAR_TOKEN deletes it, anything
    # else encrypts + stores.
    response: dict[str, object] = {}
    for key, value in validated.items():
        spec = SETTING_SPECS[key]
        repo = admin_repo if spec.scope == "admin_default_only" else own_repo
        if spec.secret:
            if value == CLEAR_TOKEN:
                repo.delete(key)
                response[key] = None
                continue
            if value in ("", MASKED):
                state, _ = _effective_secret_state(spec, own_repo, admin_repo)
                response[key] = MASKED if state == "stored" else None
                continue
            if not repo.set(key, value):
                raise HTTPException(500, detail=translate("error.internal", locale))
            response[key] = MASKED
        else:
            if not repo.set(key, value):
                raise HTTPException(500, detail=translate("error.internal", locale))
            response[key] = value
    return response
