"""SQLiteVecStore and batched embedding indexer tests (roadmap 3.6, architecture §4, §5)."""

from __future__ import annotations

import hashlib
import json
import threading
import time

import httpx
import pytest
from sqlalchemy import select, text

from app.config import load_settings
from app.core.secrets import SecretsBox
from app.db.engine import create_session_factory, init_engine
from app.db.vec import SQLiteVecError, ensure_virtual_tables
from app.models import Base, Chunk, IndexBuild, Project, Source
from app.providers.embeddings import OpenAICompatibleEmbeddingProvider
from app.providers.vectorstore import SQLiteVecStore, VectorRecord, VectorStore
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.indexer import index_source


def test_sqlite_vec_store_protocol_knn_filters_and_delete(config_file):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    try:
        store = SQLiteVecStore(engine, dim=4)
        assert isinstance(store, VectorStore)
        assert store.count() == 0

        # Non-unit vectors are L2-normalized automatically on upsert.
        store.upsert(
            [
                VectorRecord(
                    chunk_id=10,
                    vector=[3.0, 4.0, 0.0, 0.0],
                    source_id=1,
                    owner_id=1,
                    index_version=1,
                ),
                VectorRecord(
                    chunk_id=11,
                    vector=[0.0, 0.0, 5.0, 0.0],
                    source_id=1,
                    owner_id=1,
                    index_version=1,
                ),
                VectorRecord(
                    chunk_id=20,
                    vector=[3.0, 4.0, 0.0, 0.0],
                    source_id=2,
                    owner_id=2,
                    index_version=1,
                ),
            ]
        )
        assert store.count() == 3

        # Filter by owner_id=1 prevents owner 2's identical vector from leaking!
        hits = store.knn([0.6, 0.8, 0.0, 0.0], k=5, filters={"owner_id": 1})
        assert [h.chunk_id for h in hits] == [10, 11]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        assert hits[1].score == pytest.approx(0.0, abs=1e-5)

        # Wrong dimension is rejected loudly.
        with pytest.raises(ValueError):
            store.upsert(
                [
                    VectorRecord(
                        chunk_id=99, vector=[1.0, 0.0], source_id=1, owner_id=1, index_version=1
                    )
                ]
            )

        store.delete([10])
        assert store.count() == 2
    finally:
        engine.dispose()


def test_sqlite_vec_store_fails_fast_if_extension_unsupported(monkeypatch, config_file):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    try:
        def _boom(_conn):
            raise SQLiteVecError("load failed; see README -> Deployment")

        monkeypatch.setattr("app.providers.vectorstore.sqlite_vec.load_sqlite_vec", _boom)
        with pytest.raises(SQLiteVecError, match="README -> Deployment"):
            SQLiteVecStore(engine, dim=4)
    finally:
        engine.dispose()


def test_index_source_batches_embeddings_writes_vec0_fts5_and_holds_no_db_lock(config_file):
    """End-to-end embedding step + CRITICAL test proving no SQLite write lock is held
    during HTTP calls to the embedding server.
    """
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    box = SecretsBox(settings.settings_key)

    # Seed user, embedding settings, project, and markdown file on disk.
    raw_md = (
        "# Carpathian Bears\n\n"
        "## 1. Habitat\n"
        + ("Brown bears live in dense Carpathian mountain forests. " * 12)
        + "\n\n## 2. Monitoring\n"
        + ("Camera traps and GPS telemetry track individual bears. " * 12)
    ).encode("utf-8")
    rel_file = "uploads/bears.md"
    full_file = settings.resolved_data_dir / rel_file
    full_file.parent.mkdir(parents=True, exist_ok=True)
    full_file.write_bytes(raw_md)
    sha = hashlib.sha256(raw_md).hexdigest()

    sess = sf()
    try:
        alice = UserRepository(sess, None).create("alice", "alice-pass", role="user")
        srepo = SettingsRepository(sess, alice.id, actor=alice, secrets=box)
        srepo.set("embedding_base_url", "http://127.0.0.1:8081/v1")
        srepo.set("embedding_model_id", "bge-test.gguf")
        srepo.set("embedding_prefix_passage", "passage: ")
        srepo.set("embedding_prefix_query", "query: ")
        proj = ProjectRepository(sess, alice.id).create("Wildlife")
        src = SourceRepository(sess, alice.id).create(
            project_id=proj.id,
            kind="file",
            title="bears.md",
            file_path=rel_file,
            file_sha256=sha,
            content_sha256=sha,
        )
        sess.commit()
        alice_id, src_id = alice.id, src.id
    finally:
        sess.close()

    # Concurrency proof: while the embedding HTTP request is in flight, a separate
    # thread writes to SQLite and commits! If index_source held an open write tx,
    # SQLite WAL would raise "database is locked" (or stall past our short busy timeout).
    in_http = threading.Event()
    writer_done = threading.Event()
    concurrent_write_error: list[BaseException] = []
    seen_batches: list[list[str]] = []

    def concurrent_writer() -> None:
        if not in_http.wait(timeout=5.0):
            return
        try:
            s2 = sf()
            try:
                s2.add(Project(owner_id=alice_id, name="Concurrent Write During Embed"))
                s2.commit()
            finally:
                s2.close()
        except BaseException as exc:  # pragma: no cover
            concurrent_write_error.append(exc)
        finally:
            writer_done.set()

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        seen_batches.append(batch)
        in_http.set()
        # Wait briefly for the concurrent SQLite writer to commit while HTTP is open!
        assert writer_done.wait(timeout=5.0), "concurrent SQLite writer stalled (lock held!)"
        data = [
            {"index": idx, "embedding": [float(idx + 1), 2.0, 3.0, 4.0]}
            for idx in range(len(batch))
        ]
        return httpx.Response(200, json={"data": data})

    writer_thread = threading.Thread(target=concurrent_writer)
    writer_thread.start()

    try:
        provider = OpenAICompatibleEmbeddingProvider(
            "http://127.0.0.1:8081/v1",
            "bge-test.gguf",
            dim=4,
            prefix_query="query: ",
            prefix_passage="passage: ",
            batch_size=2,
            transport=httpx.MockTransport(embed_handler),
        )
        result = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=provider,
        )
        writer_thread.join(timeout=5.0)
        assert concurrent_write_error == []
        assert seen_batches
        assert all(item.startswith("passage: ") for batch in seen_batches for item in batch)

        assert result.index_version == 1
        assert result.embedding_dim == 4
        assert result.leaf_count >= 2

        # Verify DB rows: Source, IndexBuild, Chunks, vec0, and FTS5 all tagged index_version=1.
        s = sf()
        try:
            refreshed = s.get(Source, src_id)
            assert refreshed is not None
            assert refreshed.status == "ready"
            assert refreshed.active_index_version == 1
            assert refreshed.parser_version == "md-1"
            assert refreshed.page_count == 1

            build = s.scalar(
                select(IndexBuild).where(
                    IndexBuild.source_id == src_id, IndexBuild.index_version == 1
                )
            )
            assert build is not None and build.state == "active" and build.embedding_dim == 4

            chunks = list(s.scalars(select(Chunk).where(Chunk.source_id == src_id)))
            assert len(chunks) == result.chunk_count
            assert all(c.index_version == 1 for c in chunks)
            assert all(c.embedding_model_id == "bge-test.gguf" for c in chunks)

            fts_hits = s.execute(
                text(
                    "SELECT chunk_id, index_version FROM chunks_fts "
                    "WHERE chunks_fts MATCH 'telemetry' AND owner_id = :oid"
                ),
                {"oid": alice_id},
            ).fetchall()
            assert fts_hits and all(r[1] == 1 for r in fts_hits)
        finally:
            s.close()

        vec_store = SQLiteVecStore(engine, dim=4)
        assert vec_store.count() == result.leaf_count
        hits = vec_store.knn(
            [1.0, 2.0, 3.0, 4.0],
            k=3,
            filters={"owner_id": alice_id, "source_id": src_id, "index_version": 1},
        )
        assert hits and hits[0].score == pytest.approx(1.0, abs=1e-5)

        # Deleting the source cleans up chunks, vec0, and FTS5 cleanly.
        s = sf()
        try:
            assert SourceRepository(s, alice_id).delete(src_id) is True
            s.commit()
            assert vec_store.count() == 0
            fts_rem = s.execute(
                text("SELECT count(*) FROM chunks_fts WHERE source_id = :sid"), {"sid": src_id}
            ).scalar()
            assert fts_rem == 0
        finally:
            s.close()
    finally:
        # Ensure thread cannot dangle on failure.
        in_http.set()
        writer_thread.join(timeout=1.0)
        time.sleep(0.01)
        engine.dispose()
