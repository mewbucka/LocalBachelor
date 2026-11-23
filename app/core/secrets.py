"""Fernet encryption of stored provider secrets (architecture §13, task 2.2).

Provider API keys (``chat_api_key``, ``embedding_api_key`` — the registry
``secret=True`` keys) are stored ENCRYPTED at rest in the ``settings`` table.
The Fernet key is derived DETERMINISTICALLY from the bootstrap
``settings_key`` in ``config.yaml`` (roadmap rule 7: the bootstrap config
holds exactly two keys):

    fernet_key = base64.urlsafe_b64encode(sha256(settings_key.encode("utf-8")))

The derivation makes any high-entropy ``settings_key`` a valid Fernet source
(no 32-byte restriction) and makes key rotation possible: a new
``settings_key`` yields a new Fernet key, and
``scripts/reencrypt_settings_secrets.py`` migrates the stored rows (decrypt
with the old key, re-encrypt with the new one). Losing the ``settings_key``
makes every stored provider key UNRECOVERABLE — the app degrades to "key not
set" (never a crash, never a served ciphertext) and the settings surface
offers a localized re-enter state.

At rest, an encrypted secret row stores the Fernet token JSON-encoded in
``settings.value`` (the table's uniform typed-JSON format, architecture §3).
Rows written before task 2.2 (task 2.1) store the PLAINTEXT JSON-encoded —
the dual-format read keeps an un-migrated database working; the
re-encryption script closes the gap.
"""

from __future__ import annotations

import base64
import hashlib
import re

from cryptography.fernet import Fernet, InvalidToken

#: Minimum length of a Fernet token in base64url characters, excluding the
#: trailing ``=`` padding: version(1) + timestamp(8) + iv(16) +
#: ciphertext(>=16) + hmac(32) = 73 bytes -> 98 characters. The
#: ``cryptography`` library emits tokens WITH standard ``=`` padding
#: (``base64.urlsafe_b64encode``), so a stored token is 98-100+ characters;
#: both padded and unpadded forms are accepted.
_MIN_TOKEN_BYTES = 73
_MIN_TOKEN_CHARS = 98

#: The base64url alphabet plus 0-2 trailing ``=`` padding characters, as
#: emitted by ``base64.urlsafe_b64encode``. Fernet tokens never use ``+``/``/``.
_TOKEN_CHARS = re.compile(r"[A-Za-z0-9_-]{98,}={0,2}\Z")


def derive_fernet_key(settings_key: str) -> bytes:
    """Derive the Fernet key from the bootstrap ``settings_key``.

    Deterministic (pinned verbatim by ``tests/test_core_secrets.py``): the
    same ``settings_key`` yields the same key on any host and Python
    version, because it is pure SHA-256 + base64url. A change to this
    derivation orphans every stored key — the pinned vector is a
    regression guard, not an example.
    """
    digest = hashlib.sha256(settings_key.encode("utf-8")).digest()
    return base64.urlsafe_b64encode(digest)


def is_fernet_token(value: str) -> bool:
    """Shape check distinguishing an encrypted secret row from legacy
    plaintext (task 2.2).

    A Fernet token is ``version(1) || timestamp(8) || iv(16) ||
    ciphertext(>=16) || hmac(32)`` base64url-encoded (98+ core characters,
    with 0-2 trailing ``=`` padding as emitted by ``cryptography``); the
    version byte 0x80 makes every real token start with ``"gA"``. This is a
    SHAPE check only — the final arbiter is :meth:`SecretsBox.decrypt` (a
    failed decrypt is ``None``, never a crash), so a legacy plaintext string
    that happens to pass the shape check is never decoded as a key, only
    surfaced as the re-enter state. Real provider keys are short and
    prefixed (``sk-``, ``pk-``, ...), so the false-positive risk is
    negligible.
    """
    if len(value) < _MIN_TOKEN_CHARS or not value.startswith("gA"):
        return False
    if _TOKEN_CHARS.fullmatch(value) is None:
        return False
    try:
        raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    except ValueError:
        return False
    return len(raw) >= _MIN_TOKEN_BYTES and raw[0] == 0x80


class SecretsBoxRequired(RuntimeError):
    """A secret setting was about to be written without a ``SecretsBox``.

    Plaintext fallback is not allowed (task 2.2): the app always builds a
    box in ``create_app`` (``app.state.secrets``), so this can only fire in
    direct repository use — and it must fire LOUDLY rather than store a
    provider key in the clear.
    """


class SecretsBox:
    """Encrypt/decrypt provider secret values with the derived Fernet key.

    :meth:`encrypt` returns the token (``str``); the caller stores it
    JSON-encoded in ``settings.value``. :meth:`decrypt` returns the
    plaintext or ``None`` when the token does not decrypt (wrong/rotated/
    lost ``settings_key``, corrupted token) — a failed decrypt is a STATE,
    not an error: the app degrades to "key not set" and the settings
    surface offers the re-enter prompt.
    """

    def __init__(self, settings_key: str) -> None:
        self._fernet = Fernet(derive_fernet_key(settings_key))

    def encrypt(self, plaintext: str) -> str:
        """Fernet-encrypt a secret value (UTF-8); returns the token."""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, token: str) -> str | None:
        """Decrypt a stored token; ``None`` when it does not decrypt."""
        try:
            return self._fernet.decrypt(token.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError, UnicodeDecodeError):
            return None
