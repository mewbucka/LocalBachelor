"""Stream-then-validate citation validator tests (architecture §8; roadmap 5.3)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence

from app.config import load_settings
from app.db.engine import create_session_factory, init_engine
from app.db.vec import ensure_virtual_tables
from app.models import Base
from app.providers.chat import ChatMessage, ChatParams, StreamEvent
from app.providers.common import ConnectionStatus, estimate_tokens_fallback
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository, decode_json_field
from app.repositories.projects import ProjectRepository
from app.repositories.users import UserRepository
from app.services.chat import PreparedChatTurn, stream_chat_turn
from app.services.citations import (
    MarkerTarget,
    citation_summary,
    extract_emitted_markers,
    summarize_used_sources,
    summarize_used_sources_from_dicts,
    validate_citations,
)


def _target(marker: str, chunk_id: int, source_id: int = 1) -> MarkerTarget:
    kind = "W" if marker.startswith("W") else "S"
    return MarkerTarget(
        marker=marker,
        kind=kind,  # type: ignore[arg-type]
        chunk_id=chunk_id,
        source_id=source_id,
        source_title=f"source-{source_id}.md",
        index_version=1,
        page=1,
        heading_path="1",
        score=0.03,
        rank=1,
    )


def test_extract_emitted_markers_supports_standalone_compound_and_ignores_noise():
    text = (
        "Bears live in Carpathians [S1] and [S2, S3]. "
        "Repeat [S1] and compound [S2; W1]. "
        "Ignore [1], [note], and [Markdown link](https://example.com)."
    )
    assert extract_emitted_markers(text) == ["S1", "S2", "S3", "W1"]


def test_validate_citations_enforces_map_and_mode_rules():
    mmap = {"S1": _target("S1", 101, 10), "S2": _target("S2", 102, 20)}

    # sources_only: S1 valid, S9 unknown -> invalid, W1 disallowed -> invalid.
    strict = validate_citations(
        "Claim [S1], hallucinated [S9], web [W1].",
        mmap,
        mode="sources_only",
    )
    assert [(c.marker, c.status, c.reason) for c in strict] == [
        ("S1", "valid", None),
        ("S9", "invalid", "unknown_marker"),
        ("W1", "invalid", "disallowed_marker_kind_for_mode"),
    ]
    assert citation_summary(strict) == {"valid_count": 1, "invalid_count": 2, "has_invalid": True}
    used = summarize_used_sources(strict)
    assert len(used) == 1 and used[0]["source_id"] == 10

    # assisted mode with empty map flags fabricated [S1] and [W1].
    assisted_empty = validate_citations("Made up [S1] and [W1].", {}, mode="assisted")
    assert [c.status for c in assisted_empty] == ["invalid", "invalid"]
    assert assisted_empty[0].reason == "unknown_marker"
    assert assisted_empty[1].reason == "disallowed_marker_kind_for_mode"

    # web mode allows [W1] ONLY when present in marker_map.
    web_map = {"S1": _target("S1", 101, 10), "W1": _target("W1", 201, 30)}
    web_res = validate_citations("Local [S1], web [W1], missing [W2].", web_map, mode="web")
    assert [(c.marker, c.status) for c in web_res] == [
        ("S1", "valid"),
        ("W1", "valid"),
        ("W2", "invalid"),
    ]


def test_summarize_used_sources_sorts_markers_numerically():
    """Grouped used-source chips sort markers numerically (S1, S2, ..., S13)."""
    mmap = {
        f"S{idx}": _target(f"S{idx}", 100 + idx, 10)
        for idx in (1, 2, 3, 10, 13)
    }
    mmap["W2"] = _target("W2", 202, 10)
    mmap["W10"] = _target("W10", 210, 10)
    mmap["S12"] = _target("S12", 312, 20)
    mmap["S4"] = _target("S4", 304, 20)

    validated = validate_citations(
        "Out of order [S13, S2, W10, S1, S10, W2, S3] and second doc [S12, S4].",
        mmap,
        mode="web",
    )
    used = summarize_used_sources(validated)
    assert len(used) == 2
    assert used[0]["source_id"] == 10
    assert used[0]["markers"] == ["S1", "S2", "S3", "S10", "S13", "W2", "W10"]
    assert used[0]["marker"] == "S1"
    assert used[0]["chunk_id"] == 101
    assert used[1]["source_id"] == 20
    assert used[1]["markers"] == ["S4", "S12"]
    assert used[1]["marker"] == "S4"
    assert used[1]["chunk_id"] == 304

    # Serialized dict path produces the exact same numeric sorting.
    used_from_dicts = summarize_used_sources_from_dicts([c.to_dict() for c in validated])
    assert used_from_dicts == used


def test_stream_then_validate_streams_live_and_persists_only_after_validation(config_file):
    """Prove markers stream provisionally and DB write occurs ONLY AFTER stream + validation."""
    settings = load_settings(config_file)
    engine = init_engine(settings)
    Base.metadata.create_all(engine)
    ensure_virtual_tables(engine)
    sf = create_session_factory(engine)

    try:
        sess = sf()
        try:
            alice = UserRepository(sess, None).create("alice", "alice-pass-1", role="user")
            proj = ProjectRepository(sess, alice.id).create("Verify")
            conv = ConversationRepository(sess, alice.id).create(proj.id, "Stream check")
            umsg = MessageRepository(sess, alice.id).create(
                conversation_id=conv.id, role="user", content="Q", mode="sources_only"
            )
            sess.commit()
            owner_id, proj_id, conv_id, umsg_id = alice.id, proj.id, conv.id, umsg.id
        finally:
            sess.close()

        db_counts_during_stream: list[int] = []

        class _SpyChatProvider:
            model_id = "spy-model"
            version = "v1"

            async def stream(
                self,
                messages: Sequence[ChatMessage],
                params: ChatParams | None = None,
            ) -> AsyncIterator[StreamEvent]:
                del messages, params
                for delta in ("Fact [S1] ", "and bad [S7, W1]."):
                    # Inspect DB WHILE streaming tokens: assistant row MUST NOT exist yet!
                    s_check = sf()
                    try:
                        msgs = MessageRepository(s_check, owner_id).list_by_conversation(conv_id)
                        db_counts_during_stream.append(len(msgs))
                    finally:
                        s_check.close()
                    yield StreamEvent(type="token", delta=delta)
                yield StreamEvent(type="finish", finish_reason="stop", model_version="v1.2")

            def estimate_tokens(self, text: str) -> int:
                return estimate_tokens_fallback(text)

            async def test_connection(self) -> ConnectionStatus:
                return ConnectionStatus(ok=True)

        turn = PreparedChatTurn(
            owner_id=owner_id,
            project_id=proj_id,
            conversation_id=conv_id,
            conversation_title="Stream check",
            user_message_id=umsg_id,
            mode="sources_only",
            chat_provider=_SpyChatProvider(),
            chat_messages=(ChatMessage(role="user", content="Q"),),
            chat_params=ChatParams(temperature=0.2),
            prompt_template_version=1,
            marker_map={"S1": _target("S1", 55, 5)},
            retrieved_chunks=(),
            index_versions={5: 1},
        )

        async def _collect() -> list[tuple[str, dict[str, object]]]:
            out: list[tuple[str, dict[str, object]]] = []
            async for frame in stream_chat_turn(turn, session_factory=sf):
                ev_name = ""
                ev_data = ""
                for line in frame.splitlines():
                    if line.startswith("event:"):
                        ev_name = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        ev_data = line.split(":", 1)[1].strip()
                out.append((ev_name, json.loads(ev_data)))
            return out

        frames = asyncio.run(_collect())

        # During live streaming, ONLY the user message (count == 1) existed in DB.
        assert db_counts_during_stream == [1, 1]

        # Provisional markers streamed in `token` events BEFORE `citations` and `done`.
        assert [f[0] for f in frames] == ["token", "token", "citations", "done"]
        assert frames[0][1]["delta"] == "Fact [S1] "
        assert frames[1][1]["delta"] == "and bad [S7, W1]."

        # Final `citations` event carries per-marker valid/invalid state.
        cit_ev = frames[2][1]
        assert cit_ev["valid_count"] == 1
        assert cit_ev["invalid_count"] == 2
        assert cit_ev["has_invalid"] is True
        cits = cit_ev["citations"]
        assert isinstance(cits, list)
        assert [(c["marker"], c["status"]) for c in cits] == [
            ("S1", "valid"),
            ("S7", "invalid"),
            ("W1", "invalid"),
        ]

        # After completion, assistant message IS persisted with validated citation state.
        s_after = sf()
        try:
            msgs = MessageRepository(s_after, owner_id).list_by_conversation(conv_id)
            assert len(msgs) == 2
            saved_cits = decode_json_field(msgs[1].citations)
            assert [(c["marker"], c["status"]) for c in saved_cits] == [
                ("S1", "valid"),
                ("S7", "invalid"),
                ("W1", "invalid"),
            ]
        finally:
            s_after.close()
    finally:
        engine.dispose()
