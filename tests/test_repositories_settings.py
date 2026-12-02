"""Tenant-isolation tests for SettingsRepository (architecture §11, task 1.7).

The mandatory A≠B negative suite for the settings entity: a user cannot
read or write another user's settings rows. Settings are personal data:

- A personal namespace (``owner_id`` = a user) can be bound only by that
  owner (while active) — even an admin cannot bind another user's personal
  settings (mirrors ``UserRepository.set_lang``'s no-admin-bypass rule).
- The admin-default namespace (``owner_id`` NULL) is readable by all (the
  §3 fallback) but writable by an active admin only.

Task 1.7: the repository is constructed per tenant (``SettingsRepository(
session, owner_id, actor=...)``); cross-tenant access is refused LOUDLY
(``PermissionError`` in the constructor, ``False`` for a refused admin-
default write), never performed silently.

Task 2.2: secret keys are Fernet-encrypted at rest by the repository's
``secrets`` box. The extra tests below pin encryption at rest, the loud
no-box rule (``SecretsBoxRequired``), the legacy/undecryptable read states,
and ``reencrypt_secret_rows`` (legacy migration, key rotation, orphans,
idempotency).
"""

import json

import pytest
from sqlalchemy import select

from app.config import load_settings
from app.core.secrets import SecretsBox, SecretsBoxRequired, is_fernet_token
from app.models import Setting
from app.repositories.settings import SettingsRepository, reencrypt_secret_rows
from app.repositories.users import UserRepository


@pytest.fixture()
def seed(db_session):
    """The seeded instance: one admin + two plain users (bootstrap, unbound)."""
    repo = UserRepository(db_session, None)
    admin = repo.create("admin1", "admin-pass", role="admin")
    alice = repo.create("alice", "alice-pass", role="user")
    bob = repo.create("bob", "bob-pass", role="user")
    db_session.commit()
    return {"session": db_session, "admin": admin, "alice": alice, "bob": bob}


@pytest.fixture()
def box(config_file):
    """The SecretsBox for the fixture config (``settings_key`` ``"b"*48``)."""
    return SecretsBox(load_settings(config_file).settings_key)


# -- personal namespace: owner only (A≠B) --------------------------------------


def test_personal_namespace_requires_its_owner(seed):
    db = seed["session"]
    # A≠B: alice cannot bind bob's personal namespace.
    with pytest.raises(PermissionError):
        SettingsRepository(db, seed["bob"].id, actor=seed["alice"])


def test_admin_cannot_bind_others_personal_namespace(seed):
    # Even an admin cannot bind another user's personal settings: settings
    # are personal data (architecture §11), not administrative surface.
    db = seed["session"]
    with pytest.raises(PermissionError):
        SettingsRepository(db, seed["alice"].id, actor=seed["admin"])
    with pytest.raises(PermissionError):
        SettingsRepository(db, seed["bob"].id, actor=seed["admin"])


def test_inactive_actor_cannot_bind_personal_namespace(seed):
    db = seed["session"]
    # Deactivating alice (an admin act) makes her own namespace unbindable:
    # the actor must be active.
    assert UserRepository(db, seed["admin"].id).set_active_admin(seed["alice"].id, False)
    db.commit()
    with pytest.raises(PermissionError):
        SettingsRepository(db, seed["alice"].id, actor=seed["alice"])


def test_owner_can_read_and_write_own_namespace(seed):
    db = seed["session"]
    assert SettingsRepository(db, seed["alice"].id, actor=seed["alice"]).set("theme", "dark")
    db.commit()
    assert SettingsRepository(db, seed["alice"].id, actor=seed["alice"]).get("theme") == "dark"


def test_personal_rows_do_not_leak_across_users(seed):
    db = seed["session"]
    assert SettingsRepository(db, seed["bob"].id, actor=seed["bob"]).set("theme", "dark")
    db.commit()
    # alice's namespace must not see bob's row — neither via get (her scope
    # is her own rows) nor via get_effective (no admin-default row exists).
    alice = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert alice.get("theme") is None
    assert alice.get_effective("theme") is None


# -- admin-default namespace (owner_id NULL) ------------------------------------


def test_admin_default_readable_by_anyone(seed):
    db = seed["session"]
    assert SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark")
    db.commit()
    # The admin-default namespace is readable without any actor.
    assert SettingsRepository(db, None).get("theme") == "dark"
    # Every user reaches it through the §3 fallback.
    for user in (seed["alice"], seed["bob"]):
        assert SettingsRepository(db, user.id, actor=user).get_effective("theme") == "dark"


def test_admin_default_writable_by_active_admin_only(seed):
    db = seed["session"]
    # No actor at all: the write is refused (False, not an exception) ...
    assert SettingsRepository(db, None).set("theme", "dark") is False
    # ... and so is a non-admin actor's.
    assert SettingsRepository(db, None, actor=seed["alice"]).set("theme", "dark") is False
    db.commit()
    # The refused writes created no row.
    assert SettingsRepository(db, None).get("theme") is None
    # An active admin: the write goes through.
    assert SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark") is True
    db.commit()
    assert SettingsRepository(db, None).get("theme") == "dark"


def test_inactive_admin_cannot_write_admin_default(seed):
    db = seed["session"]
    # A second admin is created so the last-active-admin guard permits
    # deactivating admin1, which is then done.
    admin2 = UserRepository(db, seed["admin"].id).create_admin(
        "admin2", "admin2-pass", role="admin"
    )
    db.commit()
    assert UserRepository(db, admin2.id).set_active_admin(seed["admin"].id, False)
    db.commit()
    # The deactivated admin can no longer write the shared default.
    assert SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark") is False
    db.commit()
    assert SettingsRepository(db, None).get("theme") is None


# -- get_effective: own row → admin default → None --------------------------------


def test_get_effective_own_row_wins_over_admin_default(seed):
    db = seed["session"]
    SettingsRepository(db, seed["alice"].id, actor=seed["alice"]).set("theme", "light")
    SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark")
    db.commit()
    alice = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert alice.get_effective("theme") == "light"


def test_get_effective_falls_back_to_admin_default(seed):
    db = seed["session"]
    SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark")
    db.commit()
    bob = SettingsRepository(db, seed["bob"].id, actor=seed["bob"])
    assert bob.get("theme") is None  # no personal row ...
    assert bob.get_effective("theme") == "dark"  # ... so the default applies


def test_get_effective_none_when_no_row_anywhere(seed):
    alice = SettingsRepository(seed["session"], seed["alice"].id, actor=seed["alice"])
    assert alice.get_effective("theme") is None


# -- typed JSON values + upsert semantics ------------------------------------------


def test_values_are_typed_json(seed):
    db = seed["session"]
    assert SettingsRepository(db, seed["alice"].id, actor=seed["alice"]).set(
        "prefs", {"density": "compact"}
    )
    db.commit()
    alice = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert alice.get("prefs") == {"density": "compact"}


def test_set_upserts_the_existing_row(seed):
    db = seed["session"]
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert repo.set("theme", "light") is True
    assert repo.set("theme", "dark") is True
    db.commit()
    # One row per (owner, key); the newest value wins.
    rows = list(
        db.scalars(
            select(Setting).where(Setting.owner_id == seed["alice"].id, Setting.key == "theme")
        )
    )
    assert len(rows) == 1
    assert rows[0].value == '"dark"'


def test_corrupted_value_treated_as_absent(seed):
    db = seed["session"]
    # A row with unparseable JSON is treated as absent (both for get and
    # the get_effective fallback), not as a failed request.
    db.add(Setting(owner_id=seed["alice"].id, key="theme", value="not-json"))
    SettingsRepository(db, None, actor=seed["admin"]).set("theme", "dark")
    db.commit()
    alice = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert alice.get("theme") is None
    # The fallback still reaches the intact admin-default row.
    assert alice.get_effective("theme") == "dark"


# -- task 2.2: Fernet-encrypted secrets -------------------------------------------


def test_set_secret_is_encrypted_at_rest(seed, box):
    db = seed["session"]
    assert SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box).set(
        "chat_api_key", "sk-personal"
    )
    db.commit()
    raw = db.scalar(
        select(Setting.value).where(
            Setting.owner_id == seed["alice"].id, Setting.key == "chat_api_key"
        )
    )
    assert raw is not None
    assert "sk-personal" not in raw
    assert is_fernet_token(json.loads(raw))


def test_get_secret_returns_plaintext_via_box(seed, box):
    db = seed["session"]
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    assert repo.set("chat_api_key", "sk-personal")
    db.commit()
    assert repo.get("chat_api_key") == "sk-personal"
    assert repo.get_secret("chat_api_key") == "sk-personal"
    assert repo.secret_state("chat_api_key") == "stored"


def test_set_secret_requires_a_box(seed):
    # No box: a secret write must fail LOUDLY — never a plaintext fallback.
    db = seed["session"]
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    with pytest.raises(SecretsBoxRequired):
        repo.set("chat_api_key", "sk-personal")
    # The loud failure stored nothing.
    assert db.scalar(
        select(Setting.value).where(
            Setting.owner_id == seed["alice"].id, Setting.key == "chat_api_key"
        )
    ) is None


def test_set_secret_rejects_non_string(seed, box):
    db = seed["session"]
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    with pytest.raises(TypeError):
        repo.set("chat_api_key", 12345)


def test_boxless_repository_reads_legacy_but_not_tokens(seed, box):
    # A boxless repository cannot decrypt a Fernet row (reads None) but still
    # reads a pre-2.2 legacy plaintext row (the dual-format read).
    db = seed["session"]
    box_repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    assert box_repo.set("chat_api_key", "sk-personal")
    db.add(
        Setting(
            owner_id=seed["alice"].id,
            key="embedding_api_key",
            value=json.dumps("sk-legacy"),
        )
    )
    db.commit()
    bare = SettingsRepository(db, seed["alice"].id, actor=seed["alice"])
    assert bare.get("chat_api_key") is None
    assert bare.get("embedding_api_key") == "sk-legacy"


def test_legacy_plaintext_row_still_reads_with_box(seed, box):
    db = seed["session"]
    db.add(
        Setting(
            owner_id=seed["alice"].id,
            key="embedding_api_key",
            value=json.dumps("sk-legacy"),
        )
    )
    db.commit()
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    assert repo.get("embedding_api_key") == "sk-legacy"
    assert repo.get_secret("embedding_api_key") == "sk-legacy"
    assert repo.secret_state("embedding_api_key") == "stored"


def test_undecryptable_token_reads_as_absent(seed, box):
    # A token encrypted with a DIFFERENT settings_key (lost/rotated key):
    # the value reads as absent and the state is undecryptable.
    db = seed["session"]
    foreign = SecretsBox("a-completely-different-settings-key")
    db.add(
        Setting(
            owner_id=seed["alice"].id,
            key="chat_api_key",
            value=json.dumps(foreign.encrypt("sk-rotated-away")),
        )
    )
    db.commit()
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    assert repo.get("chat_api_key") is None
    assert repo.get_secret("chat_api_key") is None
    assert repo.secret_state("chat_api_key") == "undecryptable"


def test_secret_state_absent_when_no_row(seed, box):
    repo = SettingsRepository(seed["session"], seed["alice"].id, actor=seed["alice"], secrets=box)
    assert repo.secret_state("chat_api_key") == "absent"


def test_delete_removes_the_row(seed, box):
    db = seed["session"]
    repo = SettingsRepository(db, seed["alice"].id, actor=seed["alice"], secrets=box)
    assert repo.set("chat_api_key", "sk-personal")
    db.commit()
    assert repo.delete("chat_api_key") is True
    db.commit()
    assert repo.get("chat_api_key") is None
    assert repo.secret_state("chat_api_key") == "absent"
    # Deleting an absent row reports False.
    assert repo.delete("chat_api_key") is False


# -- reencrypt_secret_rows (task 2.2) ---------------------------------------------


def test_reencrypt_migrates_legacy_and_is_idempotent(seed, box):
    db = seed["session"]
    alice, admin = seed["alice"], seed["admin"]
    # One legacy plaintext row per namespace, plus one already-encrypted row.
    db.add(
        Setting(owner_id=alice.id, key="chat_api_key", value=json.dumps("sk-legacy-alice"))
    )
    db.add(Setting(owner_id=None, key="embedding_api_key", value=json.dumps("sk-legacy-admin")))
    assert SettingsRepository(db, alice.id, actor=alice, secrets=box).set(
        "embedding_api_key", "sk-current"
    )
    db.commit()

    report = reencrypt_secret_rows(db, box)
    db.commit()
    assert report.reencrypted == 2
    assert report.already_current == 1
    assert report.orphaned == []
    # Every row now holds a token; the values still read back.
    alice_repo = SettingsRepository(db, alice.id, actor=alice, secrets=box)
    assert alice_repo.get("chat_api_key") == "sk-legacy-alice"
    assert alice_repo.get("embedding_api_key") == "sk-current"
    admin_repo = SettingsRepository(db, None, actor=admin, secrets=box)
    assert admin_repo.get("embedding_api_key") == "sk-legacy-admin"

    # Idempotent: a second run touches nothing.
    report2 = reencrypt_secret_rows(db, box)
    db.commit()
    assert report2.reencrypted == 0
    assert report2.already_current == 3
    assert report2.orphaned == []


def test_reencrypt_rotates_and_orphans(seed):
    db = seed["session"]
    alice, bob = seed["alice"], seed["bob"]
    old_box = SecretsBox("the-old-settings-key")
    new_box = SecretsBox("the-new-settings-key")
    # A token stored under the OLD key ...
    assert SettingsRepository(db, alice.id, actor=alice, secrets=old_box).set(
        "chat_api_key", "sk-under-old-key"
    )
    # ... a pre-2.2 legacy plaintext row, ...
    db.add(
        Setting(owner_id=alice.id, key="embedding_api_key", value=json.dumps("sk-legacy"))
    )
    # ... and a token under a key that was truly LOST (neither old nor new).
    lost_box = SecretsBox("a-lost-settings-key")
    assert SettingsRepository(db, bob.id, actor=bob, secrets=lost_box).set(
        "chat_api_key", "sk-lost"
    )
    db.commit()

    report = reencrypt_secret_rows(db, new_box, old_box)
    db.commit()

    # The old-key token is decrypted (old) and re-encrypted (new); the
    # legacy row is encrypted with the new key; the lost-key row is orphaned.
    assert report.reencrypted == 2
    assert report.already_current == 0
    assert report.orphaned == [f"{bob.id}:chat_api_key"]

    alice_repo = SettingsRepository(db, alice.id, actor=alice, secrets=new_box)
    assert alice_repo.get("chat_api_key") == "sk-under-old-key"
    assert alice_repo.get("embedding_api_key") == "sk-legacy"
    # The orphaned row is undecryptable under the new key.
    bob_repo = SettingsRepository(db, bob.id, actor=bob, secrets=new_box)
    assert bob_repo.get("chat_api_key") is None
    assert bob_repo.secret_state("chat_api_key") == "undecryptable"


def test_reencrypt_rotates_per_provider_secret_rows(seed):
    db = seed["session"]
    alice = seed["alice"]
    old_box = SecretsBox("old-per-provider-key")
    new_box = SecretsBox("new-per-provider-key")
    old_repo = SettingsRepository(db, alice.id, actor=alice, secrets=old_box)
    assert old_repo.set_provider_secret(
        "chat_api_key", "openrouter", "sk-or-rotate", sync_legacy=False
    )
    assert old_repo.set_provider_secret(
        "embedding_api_key", "openai", "sk-emb-rotate", sync_legacy=False
    )
    db.commit()

    report = reencrypt_secret_rows(db, new_box, old_box)
    db.commit()
    assert report.reencrypted == 2
    assert report.orphaned == []

    new_repo = SettingsRepository(db, alice.id, actor=alice, secrets=new_box)
    assert new_repo.get_provider_secret("chat_api_key", "openrouter") == "sk-or-rotate"
    assert new_repo.get_provider_secret("embedding_api_key", "openai") == "sk-emb-rotate"
