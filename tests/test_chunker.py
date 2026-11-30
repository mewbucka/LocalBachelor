"""Recursive heading-aware chunker tests (roadmap 3.4, architecture §6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
from app.services.chunker import (
    BASE_CHUNK_CONFIG_VERSION,
    ChunkConfig,
    chunk_document,
    compute_chunk_config_version,
)
from app.services.extractors import PageSpan, ParsedDoc, parse_document

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_chunk_config_defaults_validation_and_versioning():
    default_cfg = ChunkConfig()
    assert default_cfg.target_tokens == 400
    assert default_cfg.overlap_tokens == 60
    assert default_cfg.version == BASE_CHUNK_CONFIG_VERSION == 1

    # Any parameter change yields a distinct integer chunk_config_version.
    other = ChunkConfig(target_tokens=300, overlap_tokens=60)
    assert other.version != default_cfg.version
    assert isinstance(other.version, int) and other.version > 0
    assert compute_chunk_config_version(300, 60) == other.version

    with pytest.raises(ValueError):
        ChunkConfig(target_tokens=0, overlap_tokens=0)
    with pytest.raises(ValueError):
        ChunkConfig(target_tokens=100, overlap_tokens=100)
    with pytest.raises(ValueError):
        ChunkConfig(target_tokens=100, overlap_tokens=-1)


def test_chunk_config_from_settings_reads_admin_defaults(db_session):
    assert ChunkConfig.from_settings(db_session) == ChunkConfig(400, 60)

    admin = UserRepository(db_session, None).create("admin1", "admin-pass", role="admin")
    repo = SettingsRepository(db_session, None, actor=admin)
    assert repo.set("chunk_target_tokens", 512)
    assert repo.set("chunk_overlap_tokens", 80)
    db_session.commit()

    cfg = ChunkConfig.from_settings(db_session)
    assert cfg.target_tokens == 512
    assert cfg.overlap_tokens == 80
    assert cfg.version != 1


def test_heading_aware_chunking_on_eval_docs_preserves_offsets_and_paths():
    for filename, expected_lang in (
        ("en_bear_monitoring.md", "en"),
        ("uk_bear_population.md", "uk"),
    ):
        raw = (REPO_ROOT / "evals" / "docs" / filename).read_bytes()
        doc = parse_document(raw, filename=filename)
        # Small target forces parent + child splits within heading sections.
        cfg = ChunkConfig(target_tokens=120, overlap_tokens=20)
        drafts = chunk_document(doc, config=cfg)

        assert drafts
        parents = [d for d in drafts if d.is_parent]
        children = [d for d in drafts if d.parent_local_id is not None]
        leaves = [d for d in drafts if not d.is_parent]
        assert parents, f"expected parent chunks for {filename}"
        assert children, f"expected child chunks linked to parents for {filename}"

        by_id = {d.local_id: d for d in drafts}
        for d in drafts:
            # Exact offset invariant: slicing doc.text reproduces chunk text verbatim.
            assert doc.text[d.char_start : d.char_end] == d.text
            assert d.lang == expected_lang
            assert d.page == 1
            assert d.chunk_config_version == cfg.version
            if d.parent_local_id is not None:
                parent = by_id[d.parent_local_id]
                assert parent.is_parent is True
                assert parent.heading_path == d.heading_path
                assert parent.char_start <= d.char_start < d.char_end <= parent.char_end

        for leaf in leaves:
            assert leaf.token_count <= cfg.target_tokens


def test_overlap_links_consecutive_child_chunks():
    # Build a single section with 12 distinct sentences.
    sentences = [f"Sentence number {i} discusses bear habitat monitoring." for i in range(1, 13)]
    text = "# Section\n\n" + " ".join(sentences)
    doc = parse_document(text.encode("utf-8"), filename="overlap.md")

    cfg = ChunkConfig(target_tokens=80, overlap_tokens=25)
    drafts = chunk_document(doc, config=cfg)
    children = [d for d in drafts if d.parent_local_id is not None]
    assert len(children) >= 3

    # Consecutive children must overlap in character offsets and stay within target_tokens.
    for prev, curr in zip(children, children[1:], strict=False):
        assert prev.char_start < curr.char_start < prev.char_end
        assert curr.char_end > prev.char_end
        assert prev.token_count <= cfg.target_tokens
        assert curr.token_count <= cfg.target_tokens


def test_uses_injected_embedding_tokenizer_and_preserves_multipage_numbers():
    p1 = "alpha beta gamma delta epsilon zeta eta theta"
    p2 = "iota kappa lambda mu nu xi omicron pi"
    full_text = f"{p1}\n\n{p2}"
    doc = ParsedDoc(
        text=full_text,
        pages=(
            PageSpan(page=1, text=p1, char_start=0, char_end=len(p1)),
            PageSpan(page=2, text=p2, char_start=len(p1) + 2, char_end=len(full_text)),
        ),
        headings=(),
        parser_version="pdf-1",
        lang="en",
    )

    # Custom word-based embedding tokenizer: 1 word = 1 token.
    word_counter = lambda s: len(s.split())  # noqa: E731
    cfg = ChunkConfig(target_tokens=8, overlap_tokens=0)
    drafts = chunk_document(doc, token_counter=word_counter, config=cfg)
    leaves = [d for d in drafts if not d.is_parent]
    assert len(leaves) == 2
    assert leaves[0].page == 1
    assert leaves[0].token_count == 8
    assert leaves[1].page == 2
    assert leaves[1].token_count == 8


def test_hard_character_split_handles_unbroken_token():
    blob = "A" * 500
    doc = parse_document(blob.encode("ascii"), filename="blob.txt")
    cfg = ChunkConfig(target_tokens=50, overlap_tokens=0)
    drafts = chunk_document(doc, config=cfg)
    leaves = [d for d in drafts if not d.is_parent]
    assert len(leaves) >= 5
    for leaf in leaves:
        assert leaf.token_count <= 50
        assert doc.text[leaf.char_start : leaf.char_end] == leaf.text
