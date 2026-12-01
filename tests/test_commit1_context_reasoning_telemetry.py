"""Tests for 1M context budget, usage popover, compaction, reasoning control, and telemetry."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from alembic.config import Config
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from alembic import command
from app.core.csrf import CSRF_COOKIE
from app.core.settings_registry import SETTING_SPECS, SettingValidationError, validate_value
from app.db.engine import build_engine
from app.db.vec import ensure_virtual_tables
from app.main import create_app
from app.models import Base
from app.providers.chat import (
    AnthropicChatProvider,
    ChatMessage,
    ChatParams,
    GoogleGeminiChatProvider,
    OpenAICompatibleChatProvider,
)
from app.providers.common import detect_reasoning_support, parse_openai_model_items
from app.providers.factory import build_chat_provider
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.users import UserRepository
from tests.conftest import stamp_alembic_head


def _csrf(client: TestClient) -> str:
    return client.cookies[CSRF_COOKIE]


def _parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event: str | None = None
    cur_data: list[str] = []
    for line in raw.splitlines():
        if line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data.append(line.split(":", 1)[1].strip())
        elif line == "" and cur_event is not None:
            events.append((cur_event, json.loads("\n".join(cur_data))))
            cur_event = None
            cur_data = []
    return events


def _sse_response(*lines: str) -> httpx.Response:
    body = ("\n".join(lines) + "\n").encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


async def _collect(provider: Any, messages: list[ChatMessage], params: ChatParams | None = None):
    out = []
    async for ev in provider.stream(messages, params):
        out.append(ev)
    return out


# -- 1. Context budget up to 1M + Settings guidance & live warning -----------


def test_context_budget_and_auto_compact_registry_bounds() -> None:
    budget_spec = SETTING_SPECS["prompt_context_budget"]
    assert budget_spec.default == 65536
    assert budget_spec.min == 4096
    assert budget_spec.max == 1048576
    assert validate_value(budget_spec, 4096) == 4096
    assert validate_value(budget_spec, 1048576) == 1048576
    with pytest.raises(SettingValidationError):
        validate_value(budget_spec, 4095)
    with pytest.raises(SettingValidationError):
        validate_value(budget_spec, 1048577)

    compact_spec = SETTING_SPECS["auto_compact_threshold_pct"]
    assert compact_spec.default == 80
    assert compact_spec.min == 0
    assert compact_spec.max == 95
    assert validate_value(compact_spec, 0) == 0
    assert validate_value(compact_spec, 95) == 95
    with pytest.raises(SettingValidationError):
        validate_value(compact_spec, 96)


def test_settings_page_context_guidance_and_high_budget_warning_en_uk(config_file) -> None:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    stamp_alembic_head(app.state.engine)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        u_repo.create("petr", "petr-pass-1", role="user", lang="uk")
        session.commit()
    finally:
        session.close()

    with TestClient(app) as client:
        # EN default (65536): helper visible, warning banner hidden.
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})
        html_en = client.get("/settings").text
        assert "Recommended minimum context window is 65,536 tokens." in html_en
        assert "A context window above 262,144 tokens" in html_en
        assert 'id="lb-context-budget-warning"' in html_en
        assert 'data-threshold="262144"' in html_en
        assert 'data-threshold="262144"\n         hidden' in html_en

        # Raise budget above 262144 -> warning is rendered visible (not hidden).
        put = client.put(
            "/api/settings",
            json={"prompt_context_budget": 524288},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert put.status_code == 200
        html_en_high = client.get("/settings").text
        assert 'data-threshold="262144"\n         >' in html_en_high

        # UK user sees Ukrainian helper & warning text.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "petr", "password": "petr-pass-1"})
        html_uk = client.get("/settings").text
        assert "Рекомендоване мінімальне контекстне вікно — 65 536 токенів." in html_uk
        assert "Контекст понад 262 144 токени може помітно сповільнити обробку запиту" in html_uk
        assert "Поріг автостиснення (%)" in html_uk


# -- 2. Alembic migration 0005 roundtrip -------------------------------------


def test_alembic_0005_compaction_columns_upgrade_and_downgrade(tmp_path: Path) -> None:
    db_path = tmp_path / "compaction.db"
    repo_root = Path(__file__).resolve().parent.parent
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")
    cfg.set_section_option("app", "app_config", str(tmp_path / "missing.yaml"))

    command.upgrade(cfg, "0005")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("conversations")}
        assert {"compaction_summary", "compacted_up_to_message_id"} <= cols
    finally:
        engine.dispose()

    command.downgrade(cfg, "0004")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("conversations")}
        assert "compaction_summary" not in cols
        assert "compacted_up_to_message_id" not in cols
    finally:
        engine.dispose()

    command.upgrade(cfg, "0005")
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    try:
        cols = {c["name"] for c in inspect(engine).get_columns("conversations")}
        assert {"compaction_summary", "compacted_up_to_message_id"} <= cols
    finally:
        engine.dispose()


# -- 3. Reasoning capability auto-detection & effort forwarding --------------


def test_reasoning_detection_priority_1_and_2() -> None:
    # Priority 1: OpenRouter supported_parameters overrides name heuristics.
    assert detect_reasoning_support("vendor/custom-model", supported_parameters=["reasoning"])
    assert detect_reasoning_support(
        "vendor/custom-model", supported_parameters=["include_reasoning", "temperature"]
    )
    assert not detect_reasoning_support("openai/gpt-5", supported_parameters=["temperature"])

    # OpenRouter /models parsing populates ModelInfo.supports_reasoning.
    parsed = parse_openai_model_items(
        {
            "data": [
                {"id": "vendor/thinker", "supported_parameters": ["reasoning", "temperature"]},
                {"id": "vendor/plain", "supported_parameters": ["temperature"]},
            ]
        }
    )
    assert parsed[0].supports_reasoning is True
    assert parsed[1].supports_reasoning is False
    assert parsed[0].to_dict()["supports_reasoning"] is True

    # Priority 2: Late-2026 patterns across families.
    supported = [
        "gpt-5",
        "openai/gpt-5-mini",
        "gpt-6",
        "o1",
        "o3-mini",
        "o4-mini",
        "claude-3-7-sonnet-latest",
        "claude-3.7-sonnet",
        "claude-4-sonnet",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-5",
        "claude-sonnet-5",
        "claude-opus-5",
        "gemini-2.5-flash",
        "gemini-3-pro",
        "gemini-4-flash",
        "deep-research-pro",
        "Qwen3.8-27B-Q4_0.gguf",
        "qwen4-32b",
        "qwq-32b",
        "deepseek-r1",
        "deepseek-reasoner",
        "deepseek-v4",
        "deepseek-flash",
        "kimi-k2-0711-preview",
        "kimi-k3",
        "glm-5",
        "glm-z1-32b",
        "grok-4",
        "grok-3-mini",
        "minimax-m3",
        "mimo-v2",
        "step-5",
        "hunyuan-hy4",
        "magistral-medium",
        "custom-thinking-model",
        "custom-reasoner",
        "model-r1",
    ]
    for model_id in supported:
        assert detect_reasoning_support(model_id) is True, f"Expected True for {model_id}"

    unsupported = [
        "",
        "o1-mini",
        "openai/o1-mini",
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "claude-3-5-haiku-latest",
        "gemini-2.0-flash",
        "gemini-2.5-tts",
        "llama-3.3-70b-versatile",
        "qwen2.5-14b-instruct",
        "deepseek-chat",
        "mistral-large-latest",
    ]
    for model_id in unsupported:
        assert detect_reasoning_support(model_id) is False, f"Expected False for {model_id}"


def test_reasoning_effort_forwarding_across_adapters() -> None:
    captured: list[dict[str, Any]] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return _sse_response(
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
            "data: [DONE]",
        )

    transport = httpx.MockTransport(openai_handler)
    msgs = [ChatMessage(role="user", content="hi")]

    # OpenRouter: auto omits reasoning; off -> enabled:false; high -> effort:high.
    or_prov = build_chat_provider(
        {"chat_provider": "openrouter", "chat_model_id": "openai/gpt-5", "chat_api_key": "k"},
        transport=transport,
    )
    asyncio.run(_collect(or_prov, msgs, ChatParams(reasoning_effort="auto")))
    asyncio.run(_collect(or_prov, msgs, ChatParams(reasoning_effort="off")))
    asyncio.run(_collect(or_prov, msgs, ChatParams(reasoning_effort="high")))
    assert "reasoning" not in captured[0]
    assert captured[1]["reasoning"] == {"enabled": False}
    assert captured[2]["reasoning"] == {"effort": "high"}

    # OpenAI: off -> reasoning_effort:"none"; medium -> "medium".
    oa_prov = build_chat_provider(
        {"chat_provider": "openai", "chat_model_id": "o3", "chat_api_key": "k"},
        transport=transport,
    )
    asyncio.run(_collect(oa_prov, msgs, ChatParams(reasoning_effort="off")))
    asyncio.run(_collect(oa_prov, msgs, ChatParams(reasoning_effort="medium")))
    assert captured[3]["reasoning_effort"] == "none"
    assert captured[4]["reasoning_effort"] == "medium"

    # Local openai_compatible (llama-server): off -> chat_template_kwargs.enable_thinking=False.
    local_prov = OpenAICompatibleChatProvider(
        "http://127.0.0.1:8080/v1", "qwen3.gguf", transport=transport
    )
    asyncio.run(_collect(local_prov, msgs, ChatParams(reasoning_effort="off")))
    asyncio.run(_collect(local_prov, msgs, ChatParams(reasoning_effort="low")))
    assert captured[5]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in captured[5]
    assert captured[6]["reasoning_effort"] == "low"

    # Anthropic: off omits thinking; low/medium/high set budget_tokens 2048/8192/24576.
    ant_bodies: list[dict[str, Any]] = []

    def ant_handler(request: httpx.Request) -> httpx.Response:
        ant_bodies.append(json.loads(request.content.decode("utf-8")))
        return _sse_response(
            "event: message_stop",
            'data: {"type":"message_stop"}',
        )

    ant_prov = AnthropicChatProvider(
        "https://api.anthropic.com/v1",
        "claude-sonnet-4-5",
        api_key="sk-ant",
        transport=httpx.MockTransport(ant_handler),
    )
    asyncio.run(_collect(ant_prov, msgs, ChatParams(temperature=0.2, reasoning_effort="off")))
    asyncio.run(_collect(ant_prov, msgs, ChatParams(temperature=0.2, reasoning_effort="low")))
    asyncio.run(_collect(ant_prov, msgs, ChatParams(temperature=0.2, reasoning_effort="medium")))
    asyncio.run(_collect(ant_prov, msgs, ChatParams(temperature=0.2, reasoning_effort="high")))
    assert "thinking" not in ant_bodies[0]
    assert ant_bodies[1]["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert "temperature" not in ant_bodies[1]
    assert ant_bodies[2]["thinking"] == {"type": "enabled", "budget_tokens": 8192}
    assert ant_bodies[2]["max_tokens"] > 8192
    assert ant_bodies[3]["thinking"] == {"type": "enabled", "budget_tokens": 24576}
    assert ant_bodies[3]["max_tokens"] > 24576

    # Google: Gemini 3+ uses thinkingLevel (never thinkingBudget); Gemini 2.5 uses thinkingBudget.
    goog_bodies: list[dict[str, Any]] = []

    def goog_handler(request: httpx.Request) -> httpx.Response:
        goog_bodies.append(json.loads(request.content.decode("utf-8")))
        return _sse_response(
            'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}'
        )

    g3 = GoogleGeminiChatProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-3-pro",
        api_key="g",
        transport=httpx.MockTransport(goog_handler),
    )
    asyncio.run(_collect(g3, msgs, ChatParams(reasoning_effort="high")))
    asyncio.run(_collect(g3, msgs, ChatParams(reasoning_effort="off")))
    tc_g3_high = goog_bodies[0]["generationConfig"]["thinkingConfig"]
    assert tc_g3_high["thinkingLevel"] == "HIGH"
    assert "thinkingBudget" not in tc_g3_high
    tc_g3_off = goog_bodies[1]["generationConfig"]["thinkingConfig"]
    assert tc_g3_off["thinkingLevel"] == "MINIMAL"
    assert "thinkingBudget" not in tc_g3_off

    g25 = GoogleGeminiChatProvider(
        "https://generativelanguage.googleapis.com/v1beta",
        "gemini-2.5-flash",
        api_key="g",
        transport=httpx.MockTransport(goog_handler),
    )
    asyncio.run(_collect(g25, msgs, ChatParams(reasoning_effort="off")))
    asyncio.run(_collect(g25, msgs, ChatParams(reasoning_effort="medium")))
    tc_g25_off = goog_bodies[2]["generationConfig"]["thinkingConfig"]
    assert tc_g25_off == {"thinkingBudget": 0}
    assert "thinkingLevel" not in tc_g25_off
    tc_g25_med = goog_bodies[3]["generationConfig"]["thinkingConfig"]
    assert tc_g25_med["thinkingBudget"] == 8192
    assert "thinkingLevel" not in tc_g25_med


# -- 4. Context usage API, manual & auto compaction, speed telemetry ---------


def _seed_app(config_file, *, model_id: str = "qwen3-8b") -> tuple[FastAPI, dict[str, Any]]:
    app = create_app(config_file)
    Base.metadata.create_all(app.state.engine)
    ensure_virtual_tables(app.state.engine)
    stamp_alembic_head(app.state.engine)

    session = app.state.session_factory()
    try:
        u_repo = UserRepository(session, None)
        alice = u_repo.create("alice", "alice-pass-1", role="user", lang="en")
        bob = u_repo.create("bob", "bob-pass-1", role="user", lang="en")

        s_alice = SettingsRepository(session, alice.id, actor=alice, secrets=app.state.secrets)
        s_alice.set("chat_base_url", "http://127.0.0.1:8080/v1")
        s_alice.set("chat_model_id", model_id)
        p_alice = ProjectRepository(session, alice.id).create("Research")
        p_bob = ProjectRepository(session, bob.id).create("Bob Proj")
        session.commit()
        ctx = {
            "alice_id": alice.id,
            "bob_id": bob.id,
            "alice_proj": p_alice.id,
            "bob_proj": p_bob.id,
        }
    finally:
        session.close()
    return app, ctx


def test_llama_server_timings_and_context_usage_endpoint(config_file) -> None:
    app, ctx = _seed_app(config_file, model_id="qwen3-8b")

    def handler(request: httpx.Request) -> httpx.Response:
        return _sse_response(
            "data: "
            + json.dumps(
                {
                    "model": "qwen3-8b",
                    "choices": [{"delta": {"content": "Hello telemetry."}}],
                }
            ),
            "data: "
            + json.dumps(
                {
                    "model": "qwen3-8b",
                    "choices": [{"delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 40},
                    "timings": {
                        "predicted_per_second": 55.64,
                        "prompt_per_second": 907.31,
                    },
                }
            ),
            "data: [DONE]",
        )

    app.state.provider_transport = httpx.MockTransport(handler)

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # Project page shows reasoning selector (qwen3-8b matches) and context popover UI.
        html = client.get(f"/projects/{ctx['alice_proj']}").text
        assert 'id="lb-context-pill"' in html
        assert 'id="lb-context-popover"' in html
        assert 'id="lb-context-compact-btn"' in html
        assert 'id="lb-reasoning-control"' in html
        assert 'data-supports-reasoning="true"' in html

        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "message": "Test telemetry",
                "mode": "assisted",
                "reasoning_effort": "low",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        done = next(d for name, d in events if name == "done")
        assert done["telemetry"]["gen_tps"] == pytest.approx(55.6)
        assert done["telemetry"]["prompt_tps"] == pytest.approx(907.3)
        assert done["telemetry"]["prompt_tokens"] == 120
        assert done["telemetry"]["completion_tokens"] == 40
        assert done["provenance"]["telemetry"]["gen_tps"] == pytest.approx(55.6)
        assert done["context_usage"]["budget"] == 65536
        assert set(done["context_usage"]["breakdown"]) == {
            "system",
            "sources",
            "notes",
            "messages",
            "reserved",
            "free",
        }

        conv_id = done["conversation_id"]
        ctx_resp = client.get(f"/api/conversations/{conv_id}/context")
        assert ctx_resp.status_code == 200
        ctx_body = ctx_resp.json()
        assert ctx_body["budget"] == 65536
        assert ctx_body["used"] > 0
        assert ctx_body["can_compact"] is False

        # Cross-tenant isolation on /context and /compact.
        client.cookies.clear()
        client.post("/api/auth/login", json={"username": "bob", "password": "bob-pass-1"})
        assert client.get(f"/api/conversations/{conv_id}/context").status_code == 404
        assert (
            client.post(
                f"/api/conversations/{conv_id}/compact",
                headers={"X-CSRF-Token": _csrf(client)},
            ).status_code
            == 404
        )


def test_manual_and_auto_compaction_preserve_messages_and_inject_summary(config_file) -> None:
    app, ctx = _seed_app(config_file, model_id="gpt-4o-mini")
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        sys_text = body["messages"][0]["content"]
        if "research conversation compactor" in sys_text:
            reply = "1. Goal: Bear count.\n2. Facts: 128 traps [S1] (en_bear_monitoring.md)."
        else:
            reply = "Follow-up answer."
        return _sse_response(
            "data: " + json.dumps({"choices": [{"delta": {"content": reply}}]}),
            "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            "data: [DONE]",
        )

    app.state.provider_transport = httpx.MockTransport(handler)

    # Seed a conversation with 6 messages (3 turns) so 2 oldest messages are compactable.
    session = app.state.session_factory()
    try:
        conv = ConversationRepository(session, ctx["alice_id"]).create(
            ctx["alice_proj"], "Long thread"
        )
        m_repo = MessageRepository(session, ctx["alice_id"])
        seeded_ids = []
        for idx in range(3):
            u = m_repo.create(
                conversation_id=conv.id,
                role="user",
                content=f"Turn {idx + 1} question " + ("alpha " * 30),
                mode="assisted",
            )
            a = m_repo.create(
                conversation_id=conv.id,
                role="assistant",
                content=f"Turn {idx + 1} answer with [S1] " + ("beta " * 30),
                mode="assisted",
                citations=[
                    {
                        "marker": "S1",
                        "chunk_id": 1,
                        "source_id": 1,
                        "source_title": "en_bear_monitoring.md",
                        "status": "valid",
                    }
                ],
            )
            seeded_ids.extend([u.id, a.id])
        session.commit()
        conv_id = conv.id
    finally:
        session.close()

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"username": "alice", "password": "alice-pass-1"})

        # CSRF check enforced on POST /compact.
        assert client.post(f"/api/conversations/{conv_id}/compact").status_code == 403

        # Manual compaction succeeds and keeps all 6 messages intact in DB.
        comp = client.post(
            f"/api/conversations/{conv_id}/compact",
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert comp.status_code == 200
        comp_body = comp.json()
        assert comp_body["compacted"] is True
        assert comp_body["compacted_up_to_message_id"] == seeded_ids[1]
        assert comp_body["compacted_message_count"] == 2
        assert comp_body["kept_recent_count"] == 4

        # Compaction prompt carried source title for [S1].
        assert "en_bear_monitoring.md" in captured_payloads[0]["messages"][1]["content"]

        # All 6 original messages remain intact in DB / GET /messages.
        msgs = client.get(f"/api/conversations/{conv_id}/messages").json()
        assert len(msgs) == 6

        # Next chat turn sends System + Compaction Summary + Recent Turns (not Turn 1 raw text).
        resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "conversation_id": conv_id,
                "message": "Next question",
                "mode": "assisted",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert resp.status_code == 200
        chat_req = captured_payloads[-1]["messages"]
        assert "128 traps [S1]" in chat_req[0]["content"]
        assert all("Turn 1 question" not in m["content"] for m in chat_req[1:])
        assert any("Turn 2 question" in m["content"] for m in chat_req[1:])

        # Now lower context budget to 4096 and threshold to 10% to trigger auto-compaction.
        client.put(
            "/api/settings",
            json={"prompt_context_budget": 4096, "auto_compact_threshold_pct": 10},
            headers={"X-CSRF-Token": _csrf(client)},
        )
        # Send another message: now there are 8 messages (6 uncompacted > 4) and usage > 10%.
        auto_resp = client.post(
            "/api/chat",
            json={
                "project_id": ctx["alice_proj"],
                "conversation_id": conv_id,
                "message": "Trigger auto compaction",
                "mode": "assisted",
            },
            headers={"X-CSRF-Token": _csrf(client)},
        )
        assert auto_resp.status_code == 200
        auto_events = _parse_sse(auto_resp.text)
        status_events = [d for name, d in auto_events if name == "status"]
        assert any(ev.get("status") == "compacting" for ev in status_events)
        assert any(ev.get("status") == "compacted" for ev in status_events)
        # Backend fallback telemetry populated even when llama-server timings are absent.
        done_ev = next(d for name, d in auto_events if name == "done")
        assert done_ev["telemetry"]["gen_tps"] is not None
        assert done_ev["telemetry"]["ttft_s"] is not None
