"""Tests for the versioned JSON eval runner and CLI (architecture §16; roadmap 4.4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.evals import (
    DEFAULT_DOCS_DIR,
    DEFAULT_FIXTURES_PATH,
    EVAL_SCHEMA_VERSION,
    EvalRunConfig,
    compare_eval_runs,
    load_eval_run,
    run_retrieval_eval,
)
from scripts.run_evals import main as run_evals_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / DEFAULT_DOCS_DIR
FIXTURES_PATH = REPO_ROOT / DEFAULT_FIXTURES_PATH


def test_run_retrieval_eval_writes_versioned_json_matching_schema(tmp_path: Path):
    out_dir = tmp_path / "runs"
    run = run_retrieval_eval(
        docs_dir=DOCS_DIR,
        fixtures_path=FIXTURES_PATH,
        output_dir=out_dir,
        run_id="baseline-400",
    )

    saved_path = out_dir / "baseline-400.json"
    assert saved_path.is_file()
    loaded = load_eval_run(saved_path)
    assert loaded == run
    assert loaded["schema_version"] == EVAL_SCHEMA_VERSION
    assert loaded["run_id"] == "baseline-400"
    assert loaded["created_at"]

    params = loaded["params"]
    assert params["chunk_config_version"] == 1
    assert params["chunk_target_tokens"] == 400
    assert params["chunk_overlap_tokens"] == 60
    assert params["embedding_model_id"] == "offline-hash-v1"
    assert params["embedding_dim"] == 256
    assert params["retrieval"] == {"candidates": 12, "top_k": 5, "rrf_k": 60}
    assert params["prompt_template_version"] == 1

    # 8 fixtures: 6 answerable with float recall, 2 unanswerable with None recall.
    assert len(loaded["results"]) == 8
    unanswerable = [r for r in loaded["results"] if r["type"] == "unanswerable"]
    assert len(unanswerable) == 2
    assert all(r["recall"] is None for r in unanswerable)

    agg = loaded["aggregates"]
    assert 0.75 <= agg["recall@5"] <= 1.0
    assert 0.85 <= agg["recall@10"] <= 1.0
    assert agg["grounded_rate"] is None
    assert agg["abstention_rate"] is None


def test_compare_eval_runs_tracks_parameter_and_metric_changes(tmp_path: Path):
    out_dir = tmp_path / "runs"
    run_a = run_retrieval_eval(
        docs_dir=DOCS_DIR,
        fixtures_path=FIXTURES_PATH,
        config=EvalRunConfig(chunk_target_tokens=400, chunk_overlap_tokens=60, rrf_k=60),
        output_dir=out_dir,
        run_id="run-a",
    )
    run_b = run_retrieval_eval(
        docs_dir=DOCS_DIR,
        fixtures_path=FIXTURES_PATH,
        config=EvalRunConfig(chunk_target_tokens=200, chunk_overlap_tokens=30, rrf_k=30),
        output_dir=out_dir,
        run_id="run-b",
    )
    assert run_a["params"]["chunk_config_version"] != run_b["params"]["chunk_config_version"]

    diff = compare_eval_runs(run_a, run_b)
    assert diff["baseline_run_id"] == "run-a"
    assert diff["candidate_run_id"] == "run-b"
    assert "chunk_target_tokens" in diff["param_changes"]
    assert "chunk_overlap_tokens" in diff["param_changes"]
    assert "retrieval" in diff["param_changes"]
    assert isinstance(diff["deltas"]["recall@5"], float)
    assert isinstance(diff["deltas"]["recall@10"], float)
    assert diff["deltas"]["grounded_rate"] is None


def test_run_evals_cli_run_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out_dir = tmp_path / "cli_runs"
    rc1 = run_evals_cli(
        [
            "--docs",
            str(DOCS_DIR),
            "--fixtures",
            str(FIXTURES_PATH),
            "--output-dir",
            str(out_dir),
            "--run-id",
            "cli-1",
            "--rrf-k",
            "60",
        ]
    )
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["aggregates"]["recall@5"] >= 0.75

    rc2 = run_evals_cli(
        [
            "--docs",
            str(DOCS_DIR),
            "--fixtures",
            str(FIXTURES_PATH),
            "--output-dir",
            str(out_dir),
            "--run-id",
            "cli-2",
            "--rrf-k",
            "40",
        ]
    )
    assert rc2 == 0
    capsys.readouterr()

    rc_cmp = run_evals_cli(
        [
            "--compare",
            str(out_dir / "cli-1.json"),
            str(out_dir / "cli-2.json"),
        ]
    )
    assert rc_cmp == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert cmp_out["baseline_run_id"] == "cli-1"
    assert cmp_out["candidate_run_id"] == "cli-2"
    assert "retrieval" in cmp_out["param_changes"]
