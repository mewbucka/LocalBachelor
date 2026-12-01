"""Tests for English system prompt templates and placeholder validation (roadmap 5.1)."""

from __future__ import annotations

import pytest

from app.repositories.users import UserRepository
from app.services.prompts import (
    DEFAULT_PROMPT_TEMPLATE_VERSION,
    DEFAULT_SYSTEM_PROMPTS,
    PROTECTED_PLACEHOLDERS,
    PromptValidationError,
    format_notes_block,
    format_sources_block,
    render_system_prompt,
    reset_system_prompt,
    resolve_system_prompt,
    save_system_prompt,
    validate_prompt_template,
)
from app.services.retrieval import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=42,
        parent_id=None,
        source_id=7,
        source_title="en_bear_monitoring.md",
        source_kind="file",
        source_url=None,
        index_version=1,
        page=1,
        heading_path="1.2",
        char_start=0,
        char_end=80,
        text="Data uses 128 camera traps and GPS collars on 23 bears {json_safe: true}.",
        matched_text="Data uses 128 camera traps and GPS collars on 23 bears {json_safe: true}.",
        expanded=False,
        score=0.032,
        rank=1,
        bm25_rank=1,
        bm25_score=4.2,
        vector_rank=1,
        vector_score=0.95,
        rrf_score=0.032,
    )


def test_default_templates_contain_protected_placeholders_and_rules():
    for mode, tpl in DEFAULT_SYSTEM_PROMPTS.items():
        validated = validate_prompt_template(tpl)
        for ph in PROTECTED_PLACEHOLDERS:
            assert ph in validated, f"{mode} template missing {ph}"
        assert "language of the user's message" in validated
        assert "[S1]" in validated

    strict = DEFAULT_SYSTEM_PROMPTS["sources_only"]
    assert "ONLY" in strict
    assert "parametric memory" in strict
    assert "ZERO citation markers" in strict

    assisted = DEFAULT_SYSTEM_PROMPTS["assisted"]
    assert "NOT restricted strictly" in assisted
    assert "general knowledge" in assisted


def test_validate_prompt_template_rejects_empty_and_missing_placeholders():
    with pytest.raises(PromptValidationError) as exc_empty:
        validate_prompt_template("   ")
    assert exc_empty.value.code == "empty_template"

    with pytest.raises(PromptValidationError) as exc_missing:
        validate_prompt_template("Answer from {{sources}} only.")
    assert exc_missing.value.code == "missing_placeholders"
    assert exc_missing.value.missing_placeholders == ("{{notes}}",)


def test_render_system_prompt_handles_curly_braces_in_sources_safely():
    sources = format_sources_block([("S1", _sample_chunk())])
    notes = format_notes_block([("Field note", "Check {brace} values.")])
    rendered = render_system_prompt(
        DEFAULT_SYSTEM_PROMPTS["sources_only"],
        sources_block=sources,
        notes_block=notes,
    )
    assert "[S1] (en_bear_monitoring.md, p.1, section 1.2)" in rendered
    assert "{json_safe: true}" in rendered
    assert "{brace}" in rendered
    assert "{{sources}}" not in rendered
    assert "{{notes}}" not in rendered


def test_admin_save_resolve_and_reset_system_prompt(db_session):
    u_repo = UserRepository(db_session, None)
    admin = u_repo.create("admin", "admin-pass-1", role="admin")
    user = u_repo.create("alice", "alice-pass-1", role="user")
    db_session.commit()

    # Default resolves to built-in v1 template.
    resolved = resolve_system_prompt(db_session, "sources_only")
    assert resolved.version == DEFAULT_PROMPT_TEMPLATE_VERSION
    assert resolved.is_custom is False

    # Non-admin cannot overwrite.
    with pytest.raises(PermissionError):
        save_system_prompt(
            db_session,
            admin=user,
            mode="sources_only",
            template="Custom {{sources}} and {{notes}}",
        )

    # Admin save persists and bumps version.
    saved = save_system_prompt(
        db_session,
        admin=admin,
        mode="assisted",
        template="Custom assisted prompt.\nSources:\n{{sources}}\nNotes:\n{{notes}}",
    )
    db_session.commit()
    assert saved.is_custom is True
    assert saved.version == DEFAULT_PROMPT_TEMPLATE_VERSION + 1

    reloaded = resolve_system_prompt(db_session, "assisted")
    assert reloaded.is_custom is True
    assert reloaded.version == saved.version
    assert "Custom assisted prompt." in reloaded.template

    # Reset restores built-in default.
    restored = reset_system_prompt(db_session, admin=admin, mode="assisted")
    db_session.commit()
    assert restored.is_custom is False
    assert restored.version == DEFAULT_PROMPT_TEMPLATE_VERSION
    assert restored.template == DEFAULT_SYSTEM_PROMPTS["assisted"]
