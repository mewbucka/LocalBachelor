"""Hybrid retrieval tests: BM25 + vector KNN -> RRF, parent expansion, isolation (roadmap 4.1)."""

from __future__ import annotations

import asyncio

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.config import load_settings
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.models import Base, Chunk, IndexBuild, Source
from app.models.base import utc_now_iso
from app.providers.embeddings import OpenAICompatibleEmbeddingProvider
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.retrieval import (
    DEFAULT_RRF_K,
    Bm25Hit,
    VectorSearchHit,
    build_fts5_query,
    fuse_rrf,
    retrieve,
)


def _seed_chunk_with_indexes(
    session: Session,
    engine: Engine,
    *,
    source: Source,
    owner_id: int,
    index_version: int,
    text_val: str,
    vector: list[float] | None,
    parent_id: int | None = None,
    heading_path: str = "",
    char_start: int = 0,
    char_end: int | None = None,
    page: int | None = 1,
    lang: str = "en",
    is_leaf: bool = True,
) -> Chunk:
    dim = len(vector) if vector is not None else 4
    chunk = Chunk(
        source_id=source.id,
        owner_id=owner_id,
        parent_id=parent_id,
        index_version=index_version,
        file_sha256="sha",
        parser_version="md-v1",
        chunk_config_version=1,
        embedding_model_id="test-emb",
        embedding_dim=dim,
        lang=lang,
        page=page,
        char_start=char_start,
        char_end=char_end if char_end is not None else char_start + len(text_val),
        token_count=max(1, len(text_val) // 2),
        heading_path=heading_path,
        text=text_val,
    )
    session.add(chunk)
    session.flush()

    if is_leaf:
        conn = session.connection()
        upsert_fts_rows(
            conn,
            [
                FtsRecord(
                    chunk_id=chunk.id,
                    source_id=source.id,
                    owner_id=owner_id,
                    index_version=index_version,
                    heading_path=heading_path,
                    text=text_val,
                )
            ],
        )
        if vector is not None:
            store = SQLiteVecStore(engine, dim=len(vector), ensure_table=False)
            store.upsert(
                [
                    VectorRecord(
                        chunk_id=chunk.id,
                        vector=vector,
                        source_id=source.id,
                        owner_id=owner_id,
                        index_version=index_version,
                    )
                ],
                conn=conn,
            )
    return chunk


def _activate_source(
    session: Session,
    source: Source,
    *,
    version: int,
    dim: int = 4,
) -> None:
    now = utc_now_iso()
    session.add(
        IndexBuild(
            source_id=source.id,
            index_version=version,
            embedding_model_id="test-emb",
            embedding_dim=dim,
            embedding_prefix_query="",
            embedding_prefix_passage="",
            chunk_config_version=1,
            parser_version="md-v1",
            file_sha256="sha",
            state="active",
            created_at=now,
            finished_at=now,
        )
    )
    source.active_index_version = version
    source.status = "ready"
    session.flush()


@pytest.fixture()
def retrieval_env(config_file):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    session = sf()
    try:
        yield session, engine
    finally:
        session.close()
        engine.dispose()


def test_build_fts5_query_sanitizes_punctuation_and_supports_ukrainian():
    assert build_fts5_query("Carpathian bear? NOT (fox) * \"exact\"!") == (
        '"Carpathian" OR "bear" OR "NOT" OR "fox" OR "exact"'
    )
    assert build_fts5_query("Карпатський парк: 1980 рік?") == (
        '"Карпатський" OR "парк" OR "1980" OR "рік"'
    )
    # Deduplicates case-insensitively.
    assert build_fts5_query("Bear bear BEAR") == '"Bear"'
    assert build_fts5_query("??? --- !!!") == ""


def test_fuse_rrf_math_and_dual_channel_boost():
    bm25 = [
        Bm25Hit(chunk_id=10, source_id=1, index_version=1, rank=1, raw_bm25=-5.0, score=5.0),
        Bm25Hit(chunk_id=20, source_id=1, index_version=1, rank=2, raw_bm25=-3.0, score=3.0),
    ]
    vec = [
        VectorSearchHit(
            chunk_id=20, source_id=1, index_version=1, rank=1, distance=0.05, score=0.95
        ),
        VectorSearchHit(
            chunk_id=30, source_id=1, index_version=1, rank=2, distance=0.20, score=0.80
        ),
    ]
    fused = fuse_rrf(bm25, vec, rrf_k=DEFAULT_RRF_K, limit=10)
    assert [r.chunk_id for r in fused] == [20, 10, 30]
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].rrf_score == pytest.approx(1 / 61)
    assert fused[2].rrf_score == pytest.approx(1 / 62)


def test_hybrid_retrieval_fuses_bm25_and_vector_with_rrf(retrieval_env):
    session, engine = retrieval_env
    alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
    proj = ProjectRepository(session, alice.id).create("Research")
    src = SourceRepository(session, alice.id).create(
        project_id=proj.id, kind="file", title="bears.md"
    )
    # Chunk A: strong both BM25 ("telemetry") and vector [1, 0, 0, 0]
    c_both = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="Satellite telemetry collars track Carpathian bears.",
        vector=[1.0, 0.0, 0.0, 0.0],
        heading_path="2. Methods",
    )
    # Chunk B: only vector match (no keyword "telemetry")
    c_vec = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="GPS tracking devices monitor seasonal home ranges.",
        vector=[0.98, 0.2, 0.0, 0.0],
        heading_path="2. Methods",
    )
    # Chunk C: only BM25 match (orthogonal vector)
    c_bm25 = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="Telemetry data archive policy is five years.",
        vector=[0.0, 0.0, 1.0, 0.0],
        heading_path="4. Governance",
    )
    _activate_source(session, src, version=1, dim=4)
    session.commit()

    result = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=proj.id,
            query="telemetry collars",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
        )
    )
    assert result.vector_used is True
    assert result.rrf_k == 60
    assert result.chunks[0].chunk_id == c_both.id
    assert {c.chunk_id for c in result.chunks} == {c_both.id, c_vec.id, c_bm25.id}
    assert result.chunks[0].bm25_rank is not None
    assert result.chunks[0].vector_rank is not None
    assert result.index_versions == {src.id: 1}


def test_parent_expansion_and_deduplication_by_parent(retrieval_env):
    session, engine = retrieval_env
    alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
    proj = ProjectRepository(session, alice.id).create("Expansion")
    src = SourceRepository(session, alice.id).create(
        project_id=proj.id, kind="file", title="doc.md"
    )
    full_section = (
        "## 1. Park\n"
        "Carpathian National Nature Park was founded in 1980. "
        "Its area covers 60000 hectares of mountain forest."
    )
    parent = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val=full_section,
        vector=None,
        parent_id=None,
        heading_path="1. Park",
        char_start=0,
        char_end=len(full_section),
        is_leaf=False,
    )
    child1 = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="Carpathian National Nature Park was founded in 1980.",
        vector=[1.0, 0.0, 0.0, 0.0],
        parent_id=parent.id,
        heading_path="1. Park",
        char_start=11,
        is_leaf=True,
    )
    child2 = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="Carpathian Park area covers 60000 hectares of mountain forest.",
        vector=[0.9, 0.4, 0.0, 0.0],
        parent_id=parent.id,
        heading_path="1. Park",
        char_start=64,
        is_leaf=True,
    )
    _activate_source(session, src, version=1, dim=4)
    session.commit()

    result = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=proj.id,
            query="Carpathian Park 1980",
            query_vector=[1.0, 0.0, 0.0, 0.0],
            top_k=5,
        )
    )
    # Both children matched in fused_candidates, but deduplicated to ONE expanded result!
    assert len(result.fused_candidates) == 2
    assert result.fused_candidates[0].deduped_into_group is None
    assert result.fused_candidates[1].deduped_into_group == parent.id

    assert len(result.chunks) == 1
    hit = result.chunks[0]
    assert hit.chunk_id == child1.id
    assert hit.parent_id == parent.id
    assert hit.expanded is True
    assert hit.text == full_section
    assert hit.matched_text == child1.text
    assert child2.id in {c.chunk_id for c in result.fused_candidates}


def test_active_index_version_filter_excludes_inactive_builds(retrieval_env):
    session, engine = retrieval_env
    alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
    proj = ProjectRepository(session, alice.id).create("Versions")
    src = SourceRepository(session, alice.id).create(
        project_id=proj.id, kind="file", title="ver.md"
    )
    # Version 1 (active)
    c_v1 = _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=1,
        text_val="Version one alpha keyword content.",
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    # Version 2 (in-flight / not yet active)
    _seed_chunk_with_indexes(
        session,
        engine,
        source=src,
        owner_id=alice.id,
        index_version=2,
        text_val="Version two alpha keyword secret building content.",
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    _activate_source(session, src, version=1, dim=4)
    session.commit()

    res_v1 = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=proj.id,
            query="alpha keyword",
            query_vector=[1.0, 0.0, 0.0, 0.0],
        )
    )
    assert [c.chunk_id for c in res_v1.chunks] == [c_v1.id]
    assert all(c.index_version == 1 for c in res_v1.chunks)
    assert all(h.index_version == 1 for h in res_v1.bm25_hits)
    assert all(h.index_version == 1 for h in res_v1.vector_hits)

    # Swap active_index_version to 2 -> only version 2 is returned.
    _activate_source(session, src, version=2, dim=4)
    session.commit()
    res_v2 = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=proj.id,
            query="alpha keyword",
            query_vector=[1.0, 0.0, 0.0, 0.0],
        )
    )
    assert len(res_v2.chunks) == 1
    assert res_v2.chunks[0].index_version == 2
    assert "Version two" in res_v2.chunks[0].text


def test_tenant_and_project_isolation(retrieval_env):
    session, engine = retrieval_env
    u_repo = UserRepository(session, None)
    alice = u_repo.create("alice", "alice-pass", role="user")
    bob = u_repo.create("bob", "bob-pass", role="user")

    alice_p1 = ProjectRepository(session, alice.id).create("Alice P1")
    alice_p2 = ProjectRepository(session, alice.id).create("Alice P2")
    bob_p1 = ProjectRepository(session, bob.id).create("Bob P1")

    s_a1 = SourceRepository(session, alice.id).create(
        project_id=alice_p1.id, kind="file", title="a1.md"
    )
    s_a2 = SourceRepository(session, alice.id).create(
        project_id=alice_p2.id, kind="file", title="a2.md"
    )
    s_b1 = SourceRepository(session, bob.id).create(
        project_id=bob_p1.id, kind="file", title="b1.md"
    )

    c_a1 = _seed_chunk_with_indexes(
        session,
        engine,
        source=s_a1,
        owner_id=alice.id,
        index_version=1,
        text_val="Unique zebra signal in Alice project one.",
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    _seed_chunk_with_indexes(
        session,
        engine,
        source=s_a2,
        owner_id=alice.id,
        index_version=1,
        text_val="Unique zebra signal in Alice project two.",
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    _seed_chunk_with_indexes(
        session,
        engine,
        source=s_b1,
        owner_id=bob.id,
        index_version=1,
        text_val="Unique zebra signal in Bob secret project.",
        vector=[1.0, 0.0, 0.0, 0.0],
    )
    _activate_source(session, s_a1, version=1, dim=4)
    _activate_source(session, s_a2, version=1, dim=4)
    _activate_source(session, s_b1, version=1, dim=4)
    session.commit()

    # Alice querying her own P1 sees ONLY Alice P1.
    res_a1 = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=alice_p1.id,
            query="Unique zebra signal",
            query_vector=[1.0, 0.0, 0.0, 0.0],
        )
    )
    assert [c.chunk_id for c in res_a1.chunks] == [c_a1.id]

    # Alice querying Bob's project ID returns empty (no cross-tenant leak).
    res_cross = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=bob_p1.id,
            query="Unique zebra signal",
            query_vector=[1.0, 0.0, 0.0, 0.0],
        )
    )
    assert res_cross.chunks == []
    assert res_cross.bm25_hits == []
    assert res_cross.vector_hits == []


def test_top_k_is_settings_driven_and_graceful_without_embeddings(retrieval_env):
    session, engine = retrieval_env
    alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
    SettingsRepository(session, alice.id, actor=alice).set("top_k", 2)
    proj = ProjectRepository(session, alice.id).create("TopK")
    src = SourceRepository(session, alice.id).create(
        project_id=proj.id, kind="file", title="many.md"
    )
    for i in range(6):
        _seed_chunk_with_indexes(
            session,
            engine,
            source=src,
            owner_id=alice.id,
            index_version=1,
            text_val=f"Carpathian ecosystem note number {i}.",
            vector=[1.0, float(i) * 0.1, 0.0, 0.0],
        )
    _activate_source(session, src, version=1, dim=4)
    session.commit()

    # Unconfigured embedding provider gracefully degrades to BM25-only without raising.
    unconfigured = OpenAICompatibleEmbeddingProvider(base_url="", model_id="")
    result = asyncio.run(
        retrieve(
            session,
            engine,
            owner_id=alice.id,
            project_id=proj.id,
            query="Carpathian ecosystem",
            embedding_provider=unconfigured,
        )
    )
    assert result.top_k == 2
    assert len(result.chunks) == 2
    assert result.vector_used is False
    assert result.vector_error is not None
    assert "not_configured" in result.vector_error
