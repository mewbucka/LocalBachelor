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

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.secrets import SecretsBox, SecretsBoxRequired, is_fernet_token
from app.core.settings_registry import SETTING_SPECS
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
    spec = SETTING_SPECS.get(key)
    if spec is not None and spec.secret:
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
    rows = session.scalars(select(Setting).where(Setting.key.in_(secret_keys))).all()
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
        spec = SETTING_SPECS.get(key)
        if spec is not None and spec.secret:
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
