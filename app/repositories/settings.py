"""SettingsRepository: owner-scoped settings access (architecture §3, §11, task 1.7).

Per-user settings with admin-default fallback (architecture §3):
``owner_id`` is the owning user's id, or NULL for the ADMIN DEFAULT row.
Isolation (architecture §11, task 1.7) — the constructor binds the
repository to a tenant:

- ``owner_id`` set (a personal namespace): the actor MUST be the owner
  (and active). Even an admin cannot bind another user's personal
  settings — settings are personal, mirroring UserRepository.set_lang's
  no-admin-bypass rule.
- ``owner_id`` None (the admin-default namespace): readable by all (it is
  the §3 fallback); writable by an active admin only.

A user reads the admin-default row only as a fallback (``get_effective``).
Values are typed JSON (architecture §3), parsed on read and serialized on
write. Secret keys (registry ``secret=True``, task 2.2) are the exception:
the stored value is the Fernet token JSON-encoded — encryption happens in
this repository via the ``SecretsBox`` the caller supplies (the app builds
one per process in ``create_app``), so no plaintext secret ever reaches the
table. A secret WRITE without a box raises ``SecretsBoxRequired`` (no
silent plaintext fallback); a stored token that does not decrypt (lost or
rotated ``settings_key``) reads as absent — a failed decrypt is "key not
set", never a crash.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.core.secrets import SecretsBox, SecretsBoxRequired, is_fernet_token
from app.core.settings_registry import (
    PROVIDER_SECRET_SPECS,
    SETTING_SPECS,
    is_secret_setting_key,
    provider_secret_key,
)
from app.models import Setting, User
from app.models.base import utc_now_iso
from app.repositories.base import TenantScopedRepository

#: The at-rest state of a secret key (task 2.2).
SecretState = Literal["absent", "stored", "undecryptable"]


def _decode_value(key: str, raw: str, box: SecretsBox | None) -> object | None:
    """Parse a stored value; secret keys decrypt the Fernet token.

    Secret rows (task 2.2) store the Fernet token JSON-encoded. Legacy rows
    (pre-2.2, task 2.1) store the plaintext JSON-encoded — the dual-format
    read keeps an un-migrated database working (the re-encryption script
    closes the gap). A token that does not decrypt (``settings_key`` lost
    or rotated) reads as ``None``; the undecryptable state itself is
    surfaced by :meth:`SettingsRepository.secret_state`.
    """
    if is_secret_setting_key(key):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(parsed, str):
            return None
        if is_fernet_token(parsed):
            return box.decrypt(parsed) if box is not None else None
        return parsed  # legacy plaintext (pre-2.2)
    try:
        return json.loads(raw)
    except ValueError:
        return None


@dataclass
class ReencryptReport:
    """The outcome of :func:`reencrypt_secret_rows` (task 2.2)."""

    #: Rows already encrypted with the current key (untouched).
    already_current: int = 0
    #: Rows migrated (legacy plaintext -> encrypted, or old key -> new key).
    reencrypted: int = 0
    #: ``"<owner_id|admin_default>:key"`` labels of rows no key could
    #: decrypt: the values are unrecoverable and must be re-entered through
    #: the settings UI.
    orphaned: list[str] = field(default_factory=list)


def _row_label(row: Setting) -> str:
    owner = "admin_default" if row.owner_id is None else str(row.owner_id)
    return f"{owner}:{row.key}"


def reencrypt_secret_rows(
    session: Session, box: SecretsBox, old_box: SecretsBox | None = None
) -> ReencryptReport:
    """Migrate/rotate every stored secret row to the current key (task 2.2).

    Two use cases, one routine (README → Bootstrap keys):

    - **Legacy migration** (no ``old_box``): rows written before task 2.2
      (plaintext JSON) are encrypted with the current key. Idempotent —
      rows already encrypted with the current key are counted
      ``already_current`` and left untouched.
    - **Rotation** (``old_box`` = the backed-up previous ``settings_key``):
      tokens the current key cannot decrypt are decrypted with the old key
      and re-encrypted with the new one.

    A row that neither key can decrypt is reported ``orphaned``
    (unrecoverable) — never raised, never silently dropped. Rows with a
    corrupt (non-JSON or non-string) value are orphaned too. An empty
    stored secret is meaningless and left untouched. The caller commits.
    """
    report = ReencryptReport()
    secret_keys = [key for key, spec in SETTING_SPECS.items() if spec.secret]
    prefix_filters = [Setting.key.like(f"{base_key}:%") for base_key in PROVIDER_SECRET_SPECS]
    rows = session.scalars(
        select(Setting).where(or_(Setting.key.in_(secret_keys), *prefix_filters))
    ).all()
    for row in rows:
        try:
            parsed = json.loads(row.value)
        except ValueError:
            report.orphaned.append(_row_label(row))
            continue
        if not isinstance(parsed, str):
            report.orphaned.append(_row_label(row))
            continue
        if is_fernet_token(parsed):
            if box.decrypt(parsed) is not None:
                report.already_current += 1
                continue
            if old_box is not None:
                old_value = old_box.decrypt(parsed)
                if old_value is not None:
                    row.value = json.dumps(box.encrypt(old_value))
                    row.updated_at = utc_now_iso()
                    report.reencrypted += 1
                    continue
            report.orphaned.append(_row_label(row))
            continue
        if parsed == "":
            continue  # an empty stored secret is meaningless; leave it
        row.value = json.dumps(box.encrypt(parsed))
        row.updated_at = utc_now_iso()
        report.reencrypted += 1
    session.flush()
    return report


class SettingsRepository(TenantScopedRepository):
    """Owner-scoped settings reads/writes; values are typed JSON.

    ``secrets`` (task 2.2): the ``SecretsBox`` that encrypts/decrypts
    secret keys (registry ``secret=True``). The app builds one per process
    (``app.state.secrets``) and passes it at every call site; a secret
    WRITE without a box raises :class:`SecretsBoxRequired` — no silent
    plaintext fallback. Non-secret keys never touch the box, so a
    repository built without one still reads and writes them.
    """

    model = Setting
    tenant_column = Setting.owner_id  # None = the admin-default namespace

    def __init__(
        self,
        session: Session,
        owner_id: int | None,
        actor: User | None = None,
        secrets: SecretsBox | None = None,
    ) -> None:
        super().__init__(session, owner_id)
        # The bound actor, kept for the admin-default write check in ``set``
        # (call sites bind it here, then call the methods without repeating
        # it).
        self._actor = actor
        # The Fernet box for secret keys (task 2.2); None in direct
        # repository use that never touches a secret key.
        self._secrets = secrets
        if owner_id is not None:
            # A personal namespace binds to its owner only: this is what
            # stops an admin (or anyone) from reading or writing another
            # user's personal settings (architecture §11).
            if actor is None or actor.id != owner_id or not actor.active:
                raise PermissionError(
                    "settings are personal: a personal namespace can only "
                    "be bound by its owner"
                )

    def get(self, key: str) -> object | None:
        """The parsed value of the bound tenant's (owner, key) row.

        On an unbound repository the bound namespace is the admin default
        (owner_id NULL). Non-secret values are typed JSON; secret values
        are decrypted (task 2.2) — the plaintext never re-enters storage.
        A corrupted (non-JSON) row, or a secret token that does not
        decrypt (lost or rotated ``settings_key``), is treated as absent
        rather than failing the request.
        """
        row = self.session.scalar(self._scoped(select(Setting).where(Setting.key == key)))
        if row is None:
            return None
        return _decode_value(key, row.value, self._secrets)

    def get_effective(self, key: str) -> object | None:
        """Per-user value with admin-default fallback (architecture §3).

        The bound user's own row wins; otherwise the admin-default row
        (owner_id NULL); otherwise None. The admin-default row is shared
        configuration (not another user's data), so this fallback read is
        the one cross-namespace read this repository performs. Secret
        values are decrypted like in :meth:`get`.
        """
        value = self.get(key)
        if value is not None:
            return value
        row = self.session.scalar(
            select(Setting).where(Setting.owner_id.is_(None), Setting.key == key)
        )
        if row is None:
            return None
        return _decode_value(key, row.value, self._secrets)

    def get_secret(self, key: str) -> str | None:
        """A secret key's decrypted value, or ``None`` (task 2.2).

        For the provider adapters: ``None`` means "no usable key" — either
        unset, or stored but undecryptable (the re-enter state is surfaced
        by the settings UI via :meth:`secret_state`, not here).
        """
        value = self.get(key)
        return value if isinstance(value, str) else None

    def secret_state(self, key: str) -> SecretState:
        """The at-rest state of a secret key in the bound namespace (2.2).

        ``stored`` — a key is stored and usable: it decrypts with the
        current ``settings_key``, or it is a legacy plaintext row (which
        still reads, pending the re-encryption script). ``undecryptable``
        — a token is stored but does NOT decrypt (the ``settings_key`` was
        lost or rotated): the value is gone and the settings surface
        offers the localized re-enter prompt. ``absent`` — no row, or an
        empty value.
        """
        row = self.session.scalar(self._scoped(select(Setting).where(Setting.key == key)))
        if row is None:
            return "absent"
        try:
            parsed = json.loads(row.value)
        except ValueError:
            return "undecryptable"
        if not isinstance(parsed, str):
            return "undecryptable"
        if is_fernet_token(parsed):
            if self._secrets is None:
                return "undecryptable"
            return "stored" if self._secrets.decrypt(parsed) is not None else "undecryptable"
        return "absent" if parsed == "" else "stored"

    def delete(self, key: str) -> bool:
        """Delete the bound tenant's (owner, key) row; ``False`` if absent.

        The explicit clear for secret keys (task 2.2): the row goes, the
        key is gone from the database.
        """
        row = self.session.scalar(self._scoped(select(Setting).where(Setting.key == key)))
        if row is None:
            return False
        self.session.delete(row)
        self.session.flush()
        return True

    def set(self, key: str, value: object) -> bool:
        """Upsert one row in the bound tenant's namespace (architecture §11).

        A personal namespace is bound by its owner only (enforced in the
        constructor) — no admin bypass; the admin-default namespace
        (owner_id None) is writable by an active admin only (the actor
        bound in the constructor). Returns False (no change) when the
        actor may not write the row.

        Secret keys (task 2.2): the value is Fernet-encrypted with the
        repository's ``secrets`` box before it reaches the table — a
        non-string value is rejected, and a missing box raises
        :class:`SecretsBoxRequired` (no silent plaintext fallback).
        """
        if self._owner_id is None:
            actor = self._actor
            if actor is None or not actor.active or actor.role != "admin":
                return False
        if is_secret_setting_key(key):
            if not isinstance(value, str):
                raise TypeError(f"secret setting {key!r} requires a string value")
            if self._secrets is None:
                raise SecretsBoxRequired(
                    "a SecretsBox (derived from config.yaml settings_key) is "
                    f"required to store the secret setting {key!r}; plaintext "
                    "fallback is not allowed"
                )
            row_value = json.dumps(self._secrets.encrypt(value))
        else:
            row_value = json.dumps(value)
        row = self.session.scalar(self._scoped(select(Setting).where(Setting.key == key)))
        if row is None:
            row = Setting(owner_id=self._owner_id, key=key)
            self.session.add(row)
        row.value = row_value
        row.updated_at = utc_now_iso()
        self.session.flush()
        return True

    def _can_write(self) -> bool:
        if self._owner_id is None:
            actor = self._actor
            return actor is not None and actor.active and actor.role == "admin"
        return True

    def _legacy_secret_owner(
        self, base_key: str, fallback_provider: str | None = None
    ) -> str:
        provider_key, valid_providers = PROVIDER_SECRET_SPECS[base_key]
        stored_provider = self.get(provider_key)
        if isinstance(stored_provider, str) and stored_provider in valid_providers:
            return stored_provider
        if fallback_provider is not None and fallback_provider in valid_providers:
            return fallback_provider
        return str(SETTING_SPECS[provider_key].default)

    def secret_state_for_provider(
        self,
        base_key: str,
        provider_id: str,
        *,
        legacy_provider: str | None = None,
    ) -> SecretState:
        """At-rest secret state for ``provider_id`` with legacy single-row fallback."""
        scoped_key = provider_secret_key(base_key, provider_id)
        scoped_state = self.secret_state(scoped_key)
        if scoped_state != "absent":
            return scoped_state
        if provider_id == self._legacy_secret_owner(base_key, legacy_provider):
            return self.secret_state(base_key)
        return "absent"

    def get_provider_secret(
        self,
        base_key: str,
        provider_id: str,
        *,
        legacy_provider: str | None = None,
    ) -> str | None:
        """Decrypted API key for ``provider_id``, falling back to legacy row if matching."""
        scoped_key = provider_secret_key(base_key, provider_id)
        scoped_state = self.secret_state(scoped_key)
        if scoped_state == "stored":
            return self.get_secret(scoped_key)
        if scoped_state == "undecryptable":
            return None
        if provider_id == self._legacy_secret_owner(base_key, legacy_provider):
            return self.get_secret(base_key)
        return None

    def migrate_legacy_secret(self, base_key: str, provider_id: str) -> bool:
        """Copy an existing legacy ``base_key`` row into ``base_key:<provider_id>`` if absent."""
        if not self._can_write():
            return False
        scoped_key = provider_secret_key(base_key, provider_id)
        scoped_row = self.session.scalar(
            self._scoped(select(Setting).where(Setting.key == scoped_key))
        )
        if scoped_row is not None:
            return False
        legacy_row = self.session.scalar(
            self._scoped(select(Setting).where(Setting.key == base_key))
        )
        if legacy_row is None:
            return False
        self.session.add(
            Setting(
                owner_id=self._owner_id,
                key=scoped_key,
                value=legacy_row.value,
                updated_at=utc_now_iso(),
            )
        )
        self.session.flush()
        return True

    def sync_legacy_secret_for_provider(self, base_key: str, provider_id: str) -> None:
        """Keep the legacy ``base_key`` row synced with the active ``provider_id`` row."""
        if not self._can_write():
            return
        scoped_key = provider_secret_key(base_key, provider_id)
        scoped_row = self.session.scalar(
            self._scoped(select(Setting).where(Setting.key == scoped_key))
        )
        legacy_row = self.session.scalar(
            self._scoped(select(Setting).where(Setting.key == base_key))
        )
        if scoped_row is not None:
            if legacy_row is None:
                legacy_row = Setting(owner_id=self._owner_id, key=base_key)
                self.session.add(legacy_row)
            legacy_row.value = scoped_row.value
            legacy_row.updated_at = utc_now_iso()
            self.session.flush()
        elif legacy_row is not None:
            self.session.delete(legacy_row)
            self.session.flush()

    def set_provider_secret(
        self,
        base_key: str,
        provider_id: str,
        value: str,
        *,
        sync_legacy: bool = True,
    ) -> bool:
        """Encrypt and persist a provider-specific API key (optionally syncing legacy row)."""
        scoped_key = provider_secret_key(base_key, provider_id)
        if not self.set(scoped_key, value):
            return False
        if sync_legacy:
            self.sync_legacy_secret_for_provider(base_key, provider_id)
        return True

    def delete_provider_secret(
        self,
        base_key: str,
        provider_id: str,
        *,
        clear_legacy: bool = True,
    ) -> bool:
        """Delete the stored API key for ``provider_id`` (optionally clearing legacy row)."""
        if not self._can_write():
            return False
        scoped_key = provider_secret_key(base_key, provider_id)
        deleted = self.delete(scoped_key)
        if clear_legacy:
            deleted = self.delete(base_key) or deleted
        return deleted


def resolve_effective_provider_id(
    base_secret_key: str,
    own_repo: SettingsRepository | None,
    admin_repo: SettingsRepository,
) -> str:
    """Resolve the effective provider ID (own -> admin_default -> code_default)."""
    provider_key, valid_providers = PROVIDER_SECRET_SPECS[base_secret_key]
    if own_repo is not None:
        own_val = own_repo.get(provider_key)
        if isinstance(own_val, str) and own_val in valid_providers:
            return own_val
    admin_val = admin_repo.get(provider_key)
    if isinstance(admin_val, str) and admin_val in valid_providers:
        return admin_val
    return str(SETTING_SPECS[provider_key].default)


def resolve_effective_provider_secret_state(
    base_secret_key: str,
    provider_id: str,
    own_repo: SettingsRepository | None,
    admin_repo: SettingsRepository,
) -> tuple[SecretState, str]:
    """Resolve ``(state, source)`` for ``provider_id`` across own -> admin_default."""
    provider_key, _ = PROVIDER_SECRET_SPECS[base_secret_key]
    code_default = str(SETTING_SPECS[provider_key].default)
    admin_legacy_owner = admin_repo._legacy_secret_owner(base_secret_key, code_default)
    if own_repo is not None:
        own_legacy_owner = own_repo._legacy_secret_owner(base_secret_key, admin_legacy_owner)
        own_state = own_repo.secret_state_for_provider(
            base_secret_key, provider_id, legacy_provider=own_legacy_owner
        )
        if own_state != "absent":
            return own_state, "own"
    admin_state = admin_repo.secret_state_for_provider(
        base_secret_key, provider_id, legacy_provider=admin_legacy_owner
    )
    if admin_state != "absent":
        return admin_state, "admin_default"
    return "absent", "code_default"


def resolve_effective_provider_secret(
    base_secret_key: str,
    provider_id: str,
    own_repo: SettingsRepository | None,
    admin_repo: SettingsRepository,
) -> str:
    """Resolve the decrypted effective API key for ``provider_id`` (never echoed)."""
    provider_key, _ = PROVIDER_SECRET_SPECS[base_secret_key]
    code_default = str(SETTING_SPECS[provider_key].default)
    admin_legacy_owner = admin_repo._legacy_secret_owner(base_secret_key, code_default)
    if own_repo is not None:
        own_legacy_owner = own_repo._legacy_secret_owner(base_secret_key, admin_legacy_owner)
        own_state = own_repo.secret_state_for_provider(
            base_secret_key, provider_id, legacy_provider=own_legacy_owner
        )
        if own_state == "stored":
            return (
                own_repo.get_provider_secret(
                    base_secret_key, provider_id, legacy_provider=own_legacy_owner
                )
                or ""
            )
        if own_state == "undecryptable":
            return ""
    return (
        admin_repo.get_provider_secret(
            base_secret_key, provider_id, legacy_provider=admin_legacy_owner
        )
        or ""
    )
