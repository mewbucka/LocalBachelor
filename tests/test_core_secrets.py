"""Fernet box tests (architecture §13, task 2.2).

The derivation is LOCKED: a change to it orphans every stored provider key,
so the pinned vector below is a regression guard, not an example. The
round-trip and decrypt-failure tests pin the state semantics: a failed
decrypt is ``None`` (the settings surface's re-enter state), never a raised
error.
"""

from app.core.secrets import SecretsBox, derive_fernet_key, is_fernet_token

# Pinned vector (cryptography Fernet): PINNED_SETTINGS_KEY derives
# PINNED_FERNET_KEY, and PINNED_TOKEN decrypts to PINNED_PLAINTEXT under
# that key (and to nothing under any other key). The token carries a
# timestamp, so a FRESH encryption is never asserted to equal it — only its
# decryption is pinned (Fernet verifies the HMAC, not the wall clock).
PINNED_SETTINGS_KEY = "0123456789abcdef"
PINNED_FERNET_KEY = "n59REfeyengfHx3d5evC3St5a_xzZcnCi1SOVkF2kp8="
PINNED_PLAINTEXT = "sk-test-0123456789abcdef"
PINNED_TOKEN = (
    "gAAAAABq-2hNlXob-PCw6Kt5nZvTbhFi52br7HgqmjzC6-U-J83Jvpi0O3De_LroyNvmy4fMGQY4"
    "kMQVYeYtiKsA4_59B0r9fMffjNusrm1Yy6HWUzNo41I="
)


def test_derivation_is_pinned():
    # The SHA-256 + base64url derivation is deterministic and locked.
    assert derive_fernet_key(PINNED_SETTINGS_KEY).decode("ascii") == PINNED_FERNET_KEY
    assert derive_fernet_key(PINNED_SETTINGS_KEY) == derive_fernet_key(PINNED_SETTINGS_KEY)
    assert derive_fernet_key("another-settings-key").decode("ascii") != PINNED_FERNET_KEY


def test_pinned_token_round_trips_under_the_pinned_key():
    box = SecretsBox(PINNED_SETTINGS_KEY)
    assert box.decrypt(PINNED_TOKEN) == PINNED_PLAINTEXT


def test_pinned_token_does_not_decrypt_under_another_key():
    box = SecretsBox("a-different-settings-key")
    assert box.decrypt(PINNED_TOKEN) is None


def test_round_trip_various_plaintexts():
    box = SecretsBox("some-settings-key")
    for plaintext in (
        "sk-1234567890",
        "",
        "ключ-український-ключ",  # non-ASCII
        "x" * 10_000,  # a long key
    ):
        token = box.encrypt(plaintext)
        assert box.decrypt(token) == plaintext
        assert is_fernet_token(token)


def test_decrypt_garbage_returns_none_not_error():
    box = SecretsBox("some-settings-key")
    for junk in ("not a token", "", "gA" + "A" * 100, "sk-plaintext-key", PINNED_TOKEN[:20]):
        assert box.decrypt(junk) is None
    # A real token under the WRONG box is also None (the rotation state).
    assert SecretsBox("wrong-settings-key").decrypt(box.encrypt("secret")) is None


def test_is_fernet_token_shape_check():
    box = SecretsBox("some-settings-key")
    token = box.encrypt("sk-1234567890")
    assert is_fernet_token(token)
    # Legacy plaintexts are never shaped like tokens (short, prefixed).
    assert not is_fernet_token("sk-1234567890")
    assert not is_fernet_token("pk-abcdefghijklmnop")
    assert not is_fernet_token("")
    # A bad alphabet is not a token even at token length.
    assert not is_fernet_token("gA" + "!" * 100)
