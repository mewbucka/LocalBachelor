"""Reranker protocol, identity stub, and retrieval pipeline wiring tests (roadmap 4.5)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from app.config import load_settings
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.models import Base, Chunk, IndexBuild
from app.models.base import utc_now_iso
from app.providers.factory import build_reranker
from app.providers.reranker import IdentityReranker, Reranker
from app.providers.reranker.base import TChunk
from app.providers.vectorstore import FtsRecord, SQLiteVecStore, VectorRecord, upsert_fts_rows
from app.repositories.projects import ProjectRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.retrieval import retrieve


class _ReverseReranker:
    """Custom test reranker that reverses chunk order to prove pipeline wiring."""

    @property
    def provider_name(self) -> str:
        return "reverse-test"

    async def rerank(self, query: str, chunks: Sequence[TChunk]) -> list[TChunk]:
        del query
        return list(reversed(chunks))


def test_identity_reranker_protocol_and_factory():
    reranker = build_reranker()
    assert isinstance(reranker, IdentityReranker)
    assert isinstance(reranker, Reranker)
    assert reranker.provider_name == "identity"

    class _Item:
        def __init__(self, text: str) -> None:
            self.text = text

    items = [_Item("first"), _Item("second"), _Item("third")]
    out = asyncio.run(reranker.rerank("q", items))
    assert out == items
    assert out is not items


def test_custom_reranker_reorders_retrieved_chunks_before_top_k(config_file):
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    session = sf()
    try:
        alice = UserRepository(session, None).create("alice", "alice-pass", role="user")
        proj = ProjectRepository(session, alice.id).create("Rerank")
        src = SourceRepository(session, alice.id).create(
            project_id=proj.id, kind="file", title="doc.md"
        )
        c1 = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=None,
            index_version=1,
            file_sha256="sha",
            parser_version="md-1",
            chunk_config_version=1,
            embedding_model_id="emb",
            embedding_dim=4,
            lang="en",
            page=1,
            char_start=0,
            char_end=30,
            token_count=10,
            heading_path="1",
            text="Carpathian alpha strong match.",
        )
        c2 = Chunk(
            source_id=src.id,
            owner_id=alice.id,
            parent_id=None,
            index_version=1,
            file_sha256="sha",
            parser_version="md-1",
            chunk_config_version=1,
            embedding_model_id="emb",
            embedding_dim=4,
            lang="en",
            page=1,
            char_start=31,
            char_end=60,
            token_count=10,
            heading_path="2",
            text="Carpathian secondary mention.",
        )
        session.add_all([c1, c2])
        session.flush()
        conn = session.connection()
        upsert_fts_rows(
            conn,
            [
                FtsRecord(c1.id, src.id, alice.id, 1, "1", c1.text),
                FtsRecord(c2.id, src.id, alice.id, 1, "2", c2.text),
            ],
        )
        store = SQLiteVecStore(engine, dim=4, ensure_table=False)
        store.upsert(
            [
                VectorRecord(c1.id, [1.0, 0.0, 0.0, 0.0], src.id, alice.id, 1),
                VectorRecord(c2.id, [0.5, 0.866, 0.0, 0.0], src.id, alice.id, 1),
            ],
            conn=conn,
        )
        now = utc_now_iso()
        session.add(
            IndexBuild(
                source_id=src.id,
                index_version=1,
                embedding_model_id="emb",
                embedding_dim=4,
                embedding_prefix_query="",
                embedding_prefix_passage="",
                chunk_config_version=1,
                parser_version="md-1",
                file_sha256="sha",
                state="active",
                created_at=now,
                finished_at=now,
            )
        )
        src.active_index_version = 1
        src.status = "ready"
        session.commit()

        default_res = asyncio.run(
            retrieve(
                session,
                engine,
                owner_id=alice.id,
                project_id=proj.id,
                query="Carpathian alpha",
                query_vector=[1.0, 0.0, 0.0, 0.0],
                top_k=2,
            )
        )
        assert [c.chunk_id for c in default_res.chunks] == [c1.id, c2.id]
        assert [c.rank for c in default_res.chunks] == [1, 2]

        custom_reranker = _ReverseReranker()
        assert isinstance(custom_reranker, Reranker)
        reranked_res = asyncio.run(
            retrieve(
                session,
                engine,
                owner_id=alice.id,
                project_id=proj.id,
                query="Carpathian alpha",
                query_vector=[1.0, 0.0, 0.0, 0.0],
                top_k=2,
                reranker=custom_reranker,
            )
        )
        assert [c.chunk_id for c in reranked_res.chunks] == [c2.id, c1.id]
        assert [c.rank for c in reranked_res.chunks] == [1, 2]
    finally:
        session.close()
        engine.dispose()
