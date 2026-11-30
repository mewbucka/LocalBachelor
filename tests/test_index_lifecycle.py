"""Index lifecycle & GC tests (roadmap 3.8, architecture §5, §7, §17 #5).

Covers:
- build new index_version alongside active version while old version keeps serving reads;
- atomic swap (active_index_version + old build -> retired + new build -> active)
  and immediate GC of retired bulk rows (Open Decision #5);
- MANDATORY mid-indexing interruption test: simulated crash mid-v2 -> old v1 still
  serves reads cleanly, no half-swapped state, startup GC abandons & purges partial v2;
- cross-dimension rebuild (dim 4 -> dim 8) with clean retirement GC across vec0 tables;
- all 4 re-index triggers (file_sha256, parser_version, chunk_config_version,
  EmbeddingFingerprint incl. prefixes);
- defense-in-depth guard refusing to purge active index_version.
"""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from sqlalchemy import select, text

from app.config import load_settings
from app.core.secrets import SecretsBox
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.models import Base, Chunk, IndexBuild, Source
from app.providers.embeddings import EmbeddingFingerprint, OpenAICompatibleEmbeddingProvider
from app.providers.vectorstore import SQLiteVecStore
from app.repositories.chunks import ChunkRepository
from app.repositories.projects import ProjectRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.index_lifecycle import (
    needs_reindex,
    purge_build_rows,
    reclaim_stale_builds_and_gc,
)
from app.services.indexer import index_source


def _make_provider(dim: int, *, model_id: str = "emb-v1", prefix_p: str = ""):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        batch = body["input"]
        vec = [1.0] + [0.0] * (dim - 1)
        data = [{"index": i, "embedding": vec} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data})

    return OpenAICompatibleEmbeddingProvider(
        "http://127.0.0.1:8081/v1",
        model_id,
        dim=dim,
        prefix_passage=prefix_p,
        transport=httpx.MockTransport(handler),
    )


def _seed_source(config_file, text_v1: bytes):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    box = SecretsBox(settings.settings_key)

    rel_path = "uploads/doc.md"
    full_path = settings.resolved_data_dir / rel_path
    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_bytes(text_v1)
    sha = hashlib.sha256(text_v1).hexdigest()

    s = sf()
    try:
        alice = UserRepository(s, None).create("alice", "alice-pass", role="user")
        proj = ProjectRepository(s, alice.id).create("Lifecycle Proj")
        src = SourceRepository(s, alice.id).create(
            project_id=proj.id,
            kind="file",
            title="doc.md",
            file_path=rel_path,
            file_sha256=sha,
            content_sha256=sha,
        )
        s.commit()
        return settings, engine, sf, box, alice.id, src.id, full_path
    finally:
        s.close()


def test_build_alongside_old_version_serves_until_atomic_swap_and_retired_gc(config_file):
    v1_bytes = b"# Bears v1\n\nAlpha version text about Carpathian bears."
    settings, engine, sf, box, alice_id, src_id, full_path = _seed_source(config_file, v1_bytes)
    try:
        r1 = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=_make_provider(4, model_id="emb-v1"),
        )
        assert r1.index_version == 1

        # Update file content for v2 rebuild (also changing embedding dim 4 -> 8!).
        v2_bytes = b"# Bears v2\n\nUpdated beta version text with new census data."
        full_path.write_bytes(v2_bytes)
        s = sf()
        src = SourceRepository(s, alice_id).get(src_id)
        assert src is not None
        src.file_sha256 = hashlib.sha256(v2_bytes).hexdigest()
        s.commit()
        s.close()

        observed_before_swap: list[tuple[int | None, list[str]]] = []

        def check_during_rebuild(sid: int, building_ver: int) -> None:
            assert building_ver == 2
            sess = sf()
            try:
                cur_src = SourceRepository(sess, alice_id).get(sid)
                assert cur_src is not None
                active_chunks = ChunkRepository(sess, alice_id).list_active_for_source(cur_src)
                observed_before_swap.append(
                    (cur_src.active_index_version, [c.text for c in active_chunks])
                )
            finally:
                sess.close()

        r2 = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=_make_provider(8, model_id="emb-v2"),
            on_before_swap=check_during_rebuild,
        )
        assert r2.index_version == 2
        assert r2.embedding_dim == 8

        # BEFORE the atomic swap, readers STILL saw ONLY v1 (alpha text)!
        assert len(observed_before_swap) == 1
        assert observed_before_swap[0][0] == 1
        assert any("Alpha version" in t for t in observed_before_swap[0][1])
        assert not any("Updated beta" in t for t in observed_before_swap[0][1])

        # AFTER atomic swap: active=2, v1 build=retired, v2 build=active, retired v1 rows GC'd!
        s = sf()
        try:
            cur = SourceRepository(s, alice_id).get(src_id)
            assert cur is not None and cur.active_index_version == 2 and cur.status == "ready"
            builds = {
                b.index_version: b.state
                for b in s.scalars(select(IndexBuild).where(IndexBuild.source_id == src_id))
            }
            assert builds == {1: "retired", 2: "active"}

            v1_chunks = list(
                s.scalars(select(Chunk).where(Chunk.source_id == src_id, Chunk.index_version == 1))
            )
            v2_chunks = ChunkRepository(s, alice_id).list_active_for_source(cur)
            assert v1_chunks == []  # retired v1 bulk rows GC'd immediately (Open Decision #5)
            assert any("Updated beta" in c.text for c in v2_chunks)

            v1_fts = s.execute(
                text(
                    "SELECT count(*) FROM chunks_fts WHERE source_id = :sid AND index_version = 1"
                ),
                {"sid": src_id},
            ).scalar()
            assert v1_fts == 0
        finally:
            s.close()

        # Old dim=4 vec0 table has 0 rows; new dim=8 vec0 table has v2 rows.
        assert SQLiteVecStore(engine, 4).count() == 0
        assert SQLiteVecStore(engine, 8).count() == r2.leaf_count
    finally:
        engine.dispose()


def test_mandatory_mid_indexing_interruption_keeps_old_version_and_gcs_partial_build(config_file):
    """MANDATORY TEST (architecture §7): crash/interruption mid-indexing of v2 ->
    v1 continues serving reads, no half-swapped state, partial v2 build GC'd cleanly.
    """
    v1_bytes = b"# Stable v1\n\nReliable active version content."
    settings, engine, sf, box, alice_id, src_id, full_path = _seed_source(config_file, v1_bytes)
    try:
        r1 = index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=_make_provider(4),
        )
        assert r1.index_version == 1

        # Simulate a hard crash right after v2 chunks/vec0/FTS5 were committed, BEFORE swap!
        full_path.write_bytes(b"# Partial v2\n\nHalf-written content from crashed build.")

        class _SimulatedProcessKill(BaseException):
            """Bypass ``except Exception`` just like SIGKILL / power loss."""

        def simulate_sigkill(_sid: int, _ver: int) -> None:
            raise _SimulatedProcessKill("SIGKILL before atomic swap")

        with pytest.raises(_SimulatedProcessKill):
            index_source(
                engine=engine,
                session_factory=sf,
                data_dir=settings.resolved_data_dir,
                secrets=box,
                owner_id=alice_id,
                source_id=src_id,
                embedding_provider=_make_provider(4),
                on_before_swap=simulate_sigkill,
            )

        # Immediately after the simulated SIGKILL (BEFORE startup reclaim even runs):
        # - active_index_version is STILL 1 (no half-swapped state!);
        # - v2 build is stranded in state='building' with partial rows;
        # - active readers STILL see ONLY v1!
        s = sf()
        try:
            cur = SourceRepository(s, alice_id).get(src_id)
            assert cur is not None and cur.active_index_version == 1
            active_chunks = ChunkRepository(s, alice_id).list_active_for_source(cur)
            assert active_chunks and all(c.index_version == 1 for c in active_chunks)
            assert all("Reliable active" in c.text for c in active_chunks)

            b2 = s.scalar(
                select(IndexBuild).where(
                    IndexBuild.source_id == src_id, IndexBuild.index_version == 2
                )
            )
            assert b2 is not None and b2.state == "building"
            partial_v2 = list(
                s.scalars(select(Chunk).where(Chunk.source_id == src_id, Chunk.index_version == 2))
            )
            assert len(partial_v2) >= 1
        finally:
            s.close()

        # Startup reclaim / GC runs on reboot -> abandons stranded v2 and purges all v2 rows!
        report = reclaim_stale_builds_and_gc(sf)
        assert report.stale_builds_abandoned == 1
        assert report.abandoned_builds_cleaned == 1
        assert report.chunks_deleted >= 1

        s = sf()
        try:
            cur = SourceRepository(s, alice_id).get(src_id)
            assert cur is not None and cur.active_index_version == 1 and cur.status == "ready"
            b2 = s.scalar(
                select(IndexBuild).where(
                    IndexBuild.source_id == src_id, IndexBuild.index_version == 2
                )
            )
            assert b2 is not None and b2.state == "abandoned" and b2.finished_at is not None

            # Zero v2 rows remain in chunks, FTS5, or vec0; v1 remains 100% intact!
            assert (
                s.scalar(
                    select(Chunk.id).where(Chunk.source_id == src_id, Chunk.index_version == 2)
                )
                is None
            )
            assert (
                s.execute(
                    text(
                        "SELECT count(*) FROM chunks_fts "
                        "WHERE source_id = :sid AND index_version = 2"
                    ),
                    {"sid": src_id},
                ).scalar()
                == 0
            )
            assert (
                s.execute(
                    text(
                        "SELECT count(*) FROM chunks_fts "
                        "WHERE source_id = :sid AND index_version = 1"
                    ),
                    {"sid": src_id},
                ).scalar()
                == r1.leaf_count
            )
            # Defense-in-depth: purging the active version is loudly refused.
            with pytest.raises(RuntimeError, match="Refusing to purge active"):
                purge_build_rows(s, src_id, 1)
        finally:
            s.close()

        assert SQLiteVecStore(engine, 4).count() == r1.leaf_count
    finally:
        engine.dispose()


def test_needs_reindex_detects_all_four_triggers(config_file):
    v1_bytes = b"# Doc\n\nContent."
    settings, engine, sf, box, alice_id, src_id, _ = _seed_source(config_file, v1_bytes)
    try:
        index_source(
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=box,
            owner_id=alice_id,
            source_id=src_id,
            embedding_provider=_make_provider(4, model_id="bge-m3", prefix_p="passage: "),
        )
        s = sf()
        try:
            src = s.get(Source, src_id)
            assert src is not None
            matching_fp = EmbeddingFingerprint("bge-m3", 4, "l2", "", "passage: ")
            assert (
                needs_reindex(
                    s,
                    src,
                    file_sha256=src.file_sha256,
                    parser_version="md-1",
                    chunk_config_version=1,
                    embedding_fingerprint=matching_fp,
                )
                is False
            )
            # 1. file_sha256 change
            assert needs_reindex(s, src, file_sha256="f" * 64) is True
            # 2. parser_version bump
            assert needs_reindex(s, src, parser_version="md-2") is True
            # 3. chunk_config_version change
            assert needs_reindex(s, src, chunk_config_version=99) is True
            # 4. embedding incompatibility (model, dim, prefix)
            fp_other_model = EmbeddingFingerprint("other", 4, "l2", "", "passage: ")
            fp_other_dim = EmbeddingFingerprint("bge-m3", 8, "l2", "", "passage: ")
            fp_other_prefix = EmbeddingFingerprint("bge-m3", 4, "l2", "", "doc: ")
            assert needs_reindex(s, src, embedding_fingerprint=fp_other_model) is True
            assert needs_reindex(s, src, embedding_fingerprint=fp_other_dim) is True
            assert needs_reindex(s, src, embedding_fingerprint=fp_other_prefix) is True
        finally:
            s.close()
    finally:
        engine.dispose()
