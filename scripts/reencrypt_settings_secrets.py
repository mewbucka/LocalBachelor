"""One-off re-encryption of stored provider secrets (roadmap task 2.2).

Two use cases, one routine (README → Bootstrap keys):

- Legacy migration: after upgrading to task 2.2, rows written by 2.1 store
  provider keys as PLAINTEXT JSON in the settings table. Run this script
  without ``--old-config``: every plaintext secret row is Fernet-encrypted
  with the current ``settings_key``. Idempotent — rows already encrypted
  with the current key are counted "already current" and left untouched.
- Key rotation: after replacing ``settings_key`` in ``config.yaml``, run
  with ``--old-config`` pointing at the backed-up config: tokens the new
  key cannot decrypt are decrypted with the old key and re-encrypted with
  the new one (legacy plaintext rows are encrypted too).

Run from the repo root with the app venv's python, with the app STOPPED
(the script commits to the same WAL-mode database the app uses):

    .venv/bin/python scripts/reencrypt_settings_secrets.py --config config.yaml
    .venv/bin/python scripts/reencrypt_settings_secrets.py \
        --config config.yaml --old-config /backup/config.yaml

Rows neither key can decrypt are reported ORPHANED (unrecoverable — the
operator re-enters them via the Settings UI) and the script exits 1.
A config it cannot load exits 2.
"""

from __future__ import annotations

import argparse
import sys

from app.config import load_settings
from app.core.secrets import SecretsBox
from app.db.engine import create_session_factory, init_engine
from app.repositories.settings import reencrypt_secret_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-encrypt stored provider secrets (roadmap task 2.2)."
    )
    parser.add_argument("--config", required=True, help="the current config.yaml")
    parser.add_argument(
        "--old-config",
        default=None,
        help="backed-up config with the previous settings_key (rotation)",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
    except Exception as exc:  # noqa: BLE001 — operator CLI: report, do not crash
        print(f"error: cannot load {args.config}: {exc}", file=sys.stderr)
        return 2
    box = SecretsBox(settings.settings_key)

    old_box: SecretsBox | None = None
    if args.old_config is not None:
        try:
            old_box = SecretsBox(load_settings(args.old_config).settings_key)
        except Exception as exc:  # noqa: BLE001
            print(f"error: cannot load {args.old_config}: {exc}", file=sys.stderr)
            return 2

    engine = init_engine(settings)
    try:
        session = create_session_factory(engine)()
        try:
            report = reencrypt_secret_rows(session, box, old_box)
            session.commit()
        finally:
            session.close()
    finally:
        engine.dispose()

    print(f"already current: {report.already_current}")
    print(f"re-encrypted:    {report.reencrypted}")
    if report.orphaned:
        print(
            f"ORPHANED ({len(report.orphaned)}): unrecoverable — "
            "re-enter these keys via the Settings UI:"
        )
        for label in report.orphaned:
            print(f"  {label}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
