"""Phase 5 schema and Alembic migration 0004 roundtrip tests (roadmap 5.2)."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from sqlalchemy import inspect

from alembic import command
from app.db.engine import build_engine


def _alembic_config_for(db_path: Path) -> Config:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    cfg.set_section_option("app", "app_config", str(db_path.parent / "nonexistent.yaml"))
    return cfg


def test_alembic_upgrade_0004_and_downgrade_roundtrip(tmp_path: Path):
    db_path = tmp_path / "phase5.db"
    cfg = _alembic_config_for(db_path)

    command.upgrade(cfg, "head")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"conversations", "messages", "notes"} <= tables
        msg_cols = {c["name"] for c in inspect(engine).get_columns("messages")}
        assert {
            "id",
            "conversation_id",
            "owner_id",
            "role",
            "content",
            "mode",
            "citations",
            "provenance",
            "created_at",
        } <= msg_cols
    finally:
        engine.dispose()

    command.downgrade(cfg, "0003")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert not ({"conversations", "messages", "notes"} & tables)
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"conversations", "messages", "notes"} <= tables
    finally:
        engine.dispose()
