"""Eval fixture validation and retrieval recall@5 / recall@10 assertions (roadmap 4.3)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.config import load_settings
from app.core.secrets import SecretsBox
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.models import Base
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository
from app.services.evals import (
    DEFAULT_DOCS_DIR,
    DEFAULT_FIXTURES_PATH,
    EVAL_SCHEMA_VERSION,
    VALID_FIXTURE_TYPES,
    OfflineHashEmbeddingProvider,
    compute_recall_at_k,
    ingest_eval_docs,
    load_eval_fixtures,
    resolve_anchor_chunk_ids,
)
from app.services.retrieval import retrieve

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / DEFAULT_DOCS_DIR
FIXTURES_PATH = REPO_ROOT / DEFAULT_FIXTURES_PATH


def test_sample_qa_fixtures_match_schema_and_cover_ua_en_and_all_types():
    fset = load_eval_fixtures(FIXTURES_PATH)
    assert fset.schema_version == EVAL_SCHEMA_VERSION
    assert len(fset.fixtures) >= 8

    langs = {f.lang for f in fset.fixtures}
    assert {"en", "uk"} <= langs

    types = {f.type for f in fset.fixtures}
    assert types == VALID_FIXTURE_TYPES

    # Both languages cover all four fixture types.
    for lang in ("en", "uk"):
        lang_types = {f.type for f in fset.fixtures if f.lang == lang}
        assert lang_types == VALID_FIXTURE_TYPES

    # Every expected source stem exists in evals/docs/.
    doc_stems = {p.stem for p in DOCS_DIR.glob("*.md")}
    assert {"en_bear_monitoring", "uk_bear_population"} <= doc_stems
    for fixture in fset.fixtures:
        if fixture.is_unanswerable:
            assert fixture.expected_chunk_ids == ()
            assert fixture.expected_source_ids == ()
        else:
            for src_stem in fixture.expected_source_ids:
                assert src_stem in doc_stems
            for anchor in fixture.expected_chunk_ids:
                stem, sec = anchor.split("#", 1)
                assert stem in doc_stems
                assert sec.isdigit()


def test_compute_recall_at_k_math():
    assert compute_recall_at_k([1, 2, 3], [], k=5) is None
    assert compute_recall_at_k([10, 20, 30], [{10, 11}, {30}], k=2) == pytest.approx(0.5)
    assert compute_recall_at_k([10, 20, 30], [{10, 11}, {30}], k=3) == pytest.approx(1.0)
    assert compute_recall_at_k([99], [{10}], k=5) == pytest.approx(0.0)


def test_eval_fixtures_end_to_end_retrieval_recall_at_5_and_10(config_file):
    """Ingest evals/docs/ via real index_source and assert recall@5 and recall@10."""
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)
    secrets = SecretsBox(settings.settings_key)

    try:
        sess = sf()
        try:
            user = UserRepository(sess, None).create("evaluator", "eval-pass-1", role="admin")
            proj = ProjectRepository(sess, user.id).create("Eval Project")
            sess.commit()
            owner_id, project_id = user.id, proj.id
        finally:
            sess.close()

        emb = OfflineHashEmbeddingProvider(dim=256)
        stem_to_src = ingest_eval_docs(
            docs_dir=DOCS_DIR,
            engine=engine,
            session_factory=sf,
            data_dir=settings.resolved_data_dir,
            secrets=secrets,
            owner_id=owner_id,
            project_id=project_id,
            embedding_provider=emb,
        )
        assert set(stem_to_src) == {"en_bear_monitoring", "uk_bear_population"}

        fset = load_eval_fixtures(FIXTURES_PATH)
        recall_5_by_id: dict[str, float] = {}
        recall_10_by_id: dict[str, float] = {}

        sess = sf()
        try:
            for fixture in fset.fixtures:
                expected_sets = [
                    resolve_anchor_chunk_ids(
                        sess, owner_id=owner_id, project_id=project_id, anchor=anchor
                    )
                    for anchor in fixture.expected_chunk_ids
                ]
                if fixture.is_unanswerable:
                    assert expected_sets == []
                    continue

                # Every declared anchor must resolve to at least one active chunk.
                for anchor, resolved_ids in zip(
                    fixture.expected_chunk_ids, expected_sets, strict=True
                ):
                    assert resolved_ids, f"Anchor {anchor!r} did not resolve to any active chunk"

                res = asyncio.run(
                    retrieve(
                        sess,
                        engine,
                        owner_id=owner_id,
                        project_id=project_id,
                        query=fixture.question,
                        embedding_provider=emb,
                        top_k=10,
                        candidates=10,
                    )
                )
                retrieved_ids = [c.chunk_id for c in res.chunks]
                r5 = compute_recall_at_k(retrieved_ids, expected_sets, k=5)
                r10 = compute_recall_at_k(retrieved_ids, expected_sets, k=10)
                assert r5 is not None and r10 is not None
                recall_5_by_id[fixture.id] = r5
                recall_10_by_id[fixture.id] = r10
        finally:
            sess.close()

        # Every monolingual exact_name & paraphrase fixture hits 1.0 recall@5.
        for fid in ("en-001", "en-002", "uk-001", "uk-002"):
            assert recall_5_by_id[fid] == pytest.approx(1.0), (
                f"{fid} recall@5={recall_5_by_id[fid]}"
            )
            assert recall_10_by_id[fid] == pytest.approx(1.0)

        # Aggregate recall@5 / recall@10 across all answerable fixtures (incl. cross-lingual).
        avg_r5 = sum(recall_5_by_id.values()) / len(recall_5_by_id)
        avg_r10 = sum(recall_10_by_id.values()) / len(recall_10_by_id)
        assert avg_r5 >= 0.75, f"recall@5 too low: {avg_r5:.3f} ({recall_5_by_id})"
        assert avg_r10 >= 0.85, f"recall@10 too low: {avg_r10:.3f} ({recall_10_by_id})"
    finally:
        engine.dispose()
