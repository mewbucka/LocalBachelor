"""Phase 3 schema, Alembic migration 0003, FTS5, and sqlite-vec tests (roadmap 3.1)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from alembic import command
from app.db.engine import build_engine
from app.db.vec import DEFAULT_VEC_DIM, SQLiteVecError, load_sqlite_vec, vec_table_name
from app.models import Chunk, IndexBuild, Job, Project, Source
from app.repositories.users import UserRepository


def _alembic_config_for(db_path: Path) -> Config:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    # Ensure env.py uses sqlalchemy.url rather than any repo-root config.yaml.
    cfg.set_section_option("app", "app_config", str(db_path.parent / "nonexistent.yaml"))
    return cfg


def test_alembic_upgrade_0003_and_downgrade_roundtrip(tmp_path: Path):
    db_path = tmp_path / "phase3.db"
    cfg = _alembic_config_for(db_path)

    command.upgrade(cfg, "head")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        expected = {"users", "settings", "projects", "sources", "chunks", "index_builds", "jobs"}
        assert expected <= tables
        assert "chunks_fts" in tables
        assert "chunks_vec" in tables

        # Verify FTS5 unicode61 works for both English and Ukrainian text.
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO chunks_fts("
                    "text, heading_path, chunk_id, source_id, owner_id, index_version"
                    ") VALUES (:t, :h, 1, 10, 2, 1)"
                ),
                {"t": "Карпатський бурий ведмідь Carpathian bear", "h": "1.1"},
            )
            hit_uk = conn.execute(
                text("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'ведмідь'")
            ).fetchone()
            hit_en = conn.execute(
                text("SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'Carpathian'")
            ).fetchone()
            assert hit_uk is not None and hit_uk[0] == 1
            assert hit_en is not None and hit_en[0] == 1

            # Verify vec0 works for cosine KNN roundtrip.
            vec = [0.0] * DEFAULT_VEC_DIM
            vec[0] = 1.0
            blob = struct.pack(f"<{DEFAULT_VEC_DIM}f", *vec)
            conn.execute(
                text(
                    "INSERT INTO chunks_vec("
                    "chunk_id, embedding, source_id, owner_id, index_version"
                    ") VALUES (1, :emb, 10, 2, 1)"
                ),
                {"emb": blob},
            )
            knn = conn.execute(
                text(
                    "SELECT chunk_id, distance FROM chunks_vec "
                    "WHERE embedding MATCH :emb AND k = 1 AND owner_id = 2"
                ),
                {"emb": blob},
            ).fetchone()
            assert knn is not None
            assert knn[0] == 1
            assert knn[1] == pytest.approx(0.0, abs=1e-6)
    finally:
        engine.dispose()

    # Downgrade to 0002 drops Phase 3 tables cleanly; re-upgrade restores them.
    command.downgrade(cfg, "0002")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        tables = set(inspect(engine).get_table_names())
        assert {"users", "settings"} <= tables
        dropped_names = (
            "projects",
            "sources",
            "chunks",
            "index_builds",
            "jobs",
            "chunks_fts",
            "chunks_vec",
        )
        for dropped in dropped_names:
            assert dropped not in tables
    finally:
        engine.dispose()

    command.upgrade(cfg, "head")


def test_orm_models_constraints_and_cascades(db_session):
    user = UserRepository(db_session, None).create("alice", "alice-pass", role="user")
    project = Project(owner_id=user.id, name="Carpathian Research")
    db_session.add(project)
    db_session.flush()

    source = Source(
        project_id=project.id,
        owner_id=user.id,
        kind="file",
        title="bears.pdf",
        file_sha256="a" * 64,
        content_sha256="b" * 64,
        parser_version="pdf-1",
    )
    db_session.add(source)
    db_session.flush()

    parent = Chunk(
        source_id=source.id,
        owner_id=user.id,
        parent_id=None,
        index_version=1,
        file_sha256="a" * 64,
        parser_version="pdf-1",
        chunk_config_version=1,
        embedding_model_id="bge-m3",
        embedding_dim=768,
        lang="uk",
        page=1,
        char_start=0,
        char_end=100,
        token_count=40,
        heading_path="1",
        text="Section 1 text",
    )
    db_session.add(parent)
    db_session.flush()

    child = Chunk(
        source_id=source.id,
        owner_id=user.id,
        parent_id=parent.id,
        index_version=1,
        file_sha256="a" * 64,
        parser_version="pdf-1",
        chunk_config_version=1,
        embedding_model_id="bge-m3",
        embedding_dim=768,
        lang="uk",
        page=1,
        char_start=0,
        char_end=50,
        token_count=20,
        heading_path="1.1",
        text="Child chunk",
    )
    db_session.add(child)

    build = IndexBuild(
        source_id=source.id,
        index_version=1,
        embedding_model_id="bge-m3",
        embedding_dim=768,
        embedding_prefix_query="query: ",
        embedding_prefix_passage="passage: ",
        chunk_config_version=1,
        parser_version="pdf-1",
        file_sha256="a" * 64,
        state="building",
    )
    db_session.add(build)

    job = Job(
        owner_id=user.id,
        kind="source.index",
        payload='{"source_id": 1}',
        state="queued",
        max_retries=3,
    )
    db_session.add(job)
    db_session.commit()

    assert child.parent_id == parent.id
    assert job.attempt_id == 0
    assert job.attempts == 0

    # UniqueConstraint(source_id, index_version) enforced on index_builds.
    dup_build = IndexBuild(
        source_id=source.id,
        index_version=1,
        embedding_model_id="bge-m3",
        embedding_dim=768,
        chunk_config_version=1,
        parser_version="pdf-1",
        file_sha256="a" * 64,
        state="building",
    )
    db_session.add(dup_build)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_load_sqlite_vec_fails_fast_when_extension_loading_unsupported():
    class _FakeConnNoExt:
        pass

    with pytest.raises(SQLiteVecError) as exc_info:
        load_sqlite_vec(_FakeConnNoExt())
    assert "README -> Deployment" in str(exc_info.value)
    assert "probe_env.py" in str(exc_info.value)

    class _FakeConnFailingEnable:
        def enable_load_extension(self, _flag: bool) -> None:
            raise RuntimeError("not authorized")

    with pytest.raises(SQLiteVecError) as exc_info2:
        load_sqlite_vec(_FakeConnFailingEnable())
    assert "README -> Deployment" in str(exc_info2.value)


def test_vec_table_name_validation():
    assert vec_table_name(DEFAULT_VEC_DIM) == "chunks_vec"
    assert vec_table_name(1024) == "chunks_vec_d1024"
    with pytest.raises(ValueError):
        vec_table_name(0)
    with pytest.raises(ValueError):
        vec_table_name(-4)
