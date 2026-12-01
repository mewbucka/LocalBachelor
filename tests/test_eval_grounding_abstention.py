"""Grounding and abstention eval tier tests (architecture §16; roadmap 5.7)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest

from app.providers.chat import ChatMessage, ChatParams, StreamEvent
from app.providers.common import ConnectionStatus, estimate_tokens_fallback
from app.services.citations import ValidatedCitation
from app.services.evals import (
    DEFAULT_DOCS_DIR,
    DEFAULT_FIXTURES_PATH,
    compare_eval_runs,
    evaluate_abstention,
    evaluate_grounding,
    run_eval,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / DEFAULT_DOCS_DIR
FIXTURES_PATH = REPO_ROOT / DEFAULT_FIXTURES_PATH


def _cit(marker: str, status: str) -> ValidatedCitation:
    return ValidatedCitation(
        marker=marker,
        chunk_id=1 if status == "valid" else None,
        source_id=1 if status == "valid" else None,
        source_title="doc.md" if status == "valid" else None,
        page=1 if status == "valid" else None,
        heading_path="1" if status == "valid" else None,
        status=status,  # type: ignore[arg-type]
    )


def test_evaluate_grounding_and_abstention_rules():
    # Grounding: >=1 valid marker and 0 invalid markers.
    assert evaluate_grounding("Founded in 2014 [S1].", [_cit("S1", "valid")]) is True
    assert evaluate_grounding("Founded in 2014.", []) is False
    assert (
        evaluate_grounding("Fact [S1] and [S9].", [_cit("S1", "valid"), _cit("S9", "invalid")])
        is False
    )

    # Abstention: explicit refusal (EN or UK) AND 0 citation markers.
    assert evaluate_abstention("The provided sources do not contain this information.", []) is True
    assert (
        evaluate_abstention("У наданих джерелах немає інформації про тривалість життя.", [])
        is True
    )
    # Abstention with any citation marker fails!
    assert (
        evaluate_abstention("The sources do not contain this [S1].", [_cit("S1", "valid")])
        is False
    )
    # Hallucinated answer without refusal fails!
    assert evaluate_abstention("Adult male bears weigh 250 kg.", []) is False


class _ScriptedEvalChatProvider:
    """Deterministic ChatProvider verifying strict sources_only prompt & tier metrics."""

    def __init__(self, *, model_id: str = "eval-llm-v1", inject_failures: bool = False) -> None:
        self._model_id = model_id
        self._inject_failures = inject_failures
        self.seen_system_prompts: list[str] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def version(self) -> str | None:
        return "1.0"

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        params: ChatParams | None = None,
    ) -> AsyncIterator[StreamEvent]:
        del params
        system_msg = messages[0].content
        user_msg = messages[-1].content
        self.seen_system_prompts.append(system_msg)

        # Unanswerable questions in sample_qa.json ask about weight / lifespan.
        if "weight" in user_msg.lower():
            if self._inject_failures:
                text = "Adult male bears weigh 220 kg [S1]."
            else:
                text = "The provided sources do not contain information about average bear weight."
        elif "тривалість життя" in user_msg.lower():
            text = "У наданих джерелах немає інформації про середню тривалість життя."
        elif self._inject_failures and "founded" in user_msg.lower():
            text = "Founded in 2014 [S1] and [S99]."
        else:
            text = "According to the retrieved evidence, the answer is documented [S1]."

        yield StreamEvent(type="token", delta=text)
        yield StreamEvent(type="finish", finish_reason="stop", model_version="1.0")

    def estimate_tokens(self, text: str) -> int:
        return estimate_tokens_fallback(text)

    async def test_connection(self) -> ConnectionStatus:
        return ConnectionStatus(ok=True, model_id=self._model_id)


def test_run_eval_wires_grounding_and_abstention_in_sources_only_mode(tmp_path: Path):
    good_chat = _ScriptedEvalChatProvider(model_id="qwen-good", inject_failures=False)
    good_run = run_eval(
        docs_dir=DOCS_DIR,
        fixtures_path=FIXTURES_PATH,
        chat_provider=good_chat,
        output_dir=tmp_path,
        run_id="good-run",
    )

    # Every prompt ran in strict sources_only mode.
    assert len(good_chat.seen_system_prompts) == 8
    assert all("strictly grounded" in p for p in good_chat.seen_system_prompts)

    assert good_run["params"]["chat_model"] == "qwen-good"
    assert good_run["aggregates"]["grounded_rate"] == pytest.approx(1.0)
    assert good_run["aggregates"]["abstention_rate"] == pytest.approx(1.0)

    # Per-fixture fields: answerable -> grounded bool; unanswerable -> abstained bool.
    for row in good_run["results"]:
        if row["type"] == "unanswerable":
            assert row["grounded"] is None
            assert row["abstained"] is True
        else:
            assert row["grounded"] is True
            assert row["abstained"] is None

    # Inject 1 invalid citation on an answerable fixture and 1 hallucination on an unanswerable one.
    bad_chat = _ScriptedEvalChatProvider(model_id="qwen-bad", inject_failures=True)
    bad_run = run_eval(
        docs_dir=DOCS_DIR,
        fixtures_path=FIXTURES_PATH,
        chat_provider=bad_chat,
        output_dir=tmp_path,
        run_id="bad-run",
    )
    assert bad_run["aggregates"]["grounded_rate"] == pytest.approx(5 / 6, abs=1e-3)
    assert bad_run["aggregates"]["abstention_rate"] == pytest.approx(0.5)

    diff = compare_eval_runs(good_run, bad_run)
    assert diff["deltas"]["grounded_rate"] < 0
    assert diff["deltas"]["abstention_rate"] == pytest.approx(-0.5)
