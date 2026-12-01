#!/usr/bin/env python3
"""CLI evaluation runner producing versioned JSON runs (architecture §16; roadmap 4.4).

Examples:
    # Run retrieval eval with offline deterministic hash embeddings
    python scripts/run_evals.py --output-dir evals/runs

    # Run with custom chunking / RRF parameters for comparison
    python scripts/run_evals.py --chunk-target 250 --chunk-overlap 40 --rrf-k 30

    # Compare two saved runs
    python scripts/run_evals.py --compare evals/runs/run_a.json evals/runs/run_b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.providers.chat import ChatProvider, OpenAICompatibleChatProvider
from app.providers.embeddings import EmbeddingProvider, OpenAICompatibleEmbeddingProvider
from app.services.evals import (
    DEFAULT_DOCS_DIR,
    DEFAULT_FIXTURES_PATH,
    EvalRunConfig,
    OfflineHashEmbeddingProvider,
    compare_eval_runs,
    load_eval_run,
    run_eval,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run LocalBachelor evaluation suite and save versioned JSON runs (§16)."
    )
    parser.add_argument(
        "--docs", type=Path, default=DEFAULT_DOCS_DIR, help="Directory of eval documents"
    )
    parser.add_argument(
        "--fixtures", type=Path, default=DEFAULT_FIXTURES_PATH, help="Path to QA fixture JSON"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evals/runs"),
        help="Directory where versioned JSON run files are saved",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit run identifier")
    parser.add_argument("--chunk-target", type=int, default=400, help="Target chunk tokens")
    parser.add_argument("--chunk-overlap", type=int, default=60, help="Chunk overlap tokens")
    parser.add_argument("--candidates", type=int, default=10, help="RRF candidate pool size")
    parser.add_argument("--top-k", type=int, default=5, help="Final retrieved top-k")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF fusion constant k")
    parser.add_argument(
        "--embedding-base-url",
        default="",
        help="Optional OpenAI-compatible embedding base URL (defaults to offline hash provider)",
    )
    parser.add_argument("--embedding-model", default="", help="Embedding model ID")
    parser.add_argument("--embedding-dim", type=int, default=0, help="Expected embedding dim")
    parser.add_argument("--embedding-prefix-query", default="", help="Query prefix")
    parser.add_argument("--embedding-prefix-passage", default="", help="Passage prefix")
    parser.add_argument(
        "--chat-base-url",
        default="",
        help="Optional OpenAI-compatible chat base URL to run grounding + abstention tiers",
    )
    parser.add_argument("--chat-model", default="", help="Chat model ID for grounding/abstention")
    parser.add_argument("--chat-api-key", default="", help="Optional chat API key")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare two saved run JSON files instead of running a new evaluation",
    )

    args = parser.parse_args(argv)

    if args.compare:
        baseline = load_eval_run(Path(args.compare[0]))
        candidate = load_eval_run(Path(args.compare[1]))
        diff = compare_eval_runs(baseline, candidate)
        print(json.dumps(diff, indent=2, ensure_ascii=False))
        return 0

    emb: EmbeddingProvider
    if args.embedding_base_url:
        emb = OpenAICompatibleEmbeddingProvider(
            base_url=args.embedding_base_url,
            model_id=args.embedding_model,
            dim=args.embedding_dim,
            prefix_query=args.embedding_prefix_query,
            prefix_passage=args.embedding_prefix_passage,
        )
    else:
        emb = OfflineHashEmbeddingProvider(dim=args.embedding_dim or 256)

    chat: ChatProvider | None = None
    if args.chat_base_url:
        chat = OpenAICompatibleChatProvider(
            base_url=args.chat_base_url,
            model_id=args.chat_model,
            api_key=args.chat_api_key or None,
        )

    cfg = EvalRunConfig(
        chunk_target_tokens=args.chunk_target,
        chunk_overlap_tokens=args.chunk_overlap,
        candidates=args.candidates,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
    )
    run = run_eval(
        docs_dir=args.docs,
        fixtures_path=args.fixtures,
        config=cfg,
        embedding_provider=emb,
        chat_provider=chat,
        output_dir=args.output_dir,
        run_id=args.run_id,
    )
    out_file = args.output_dir / f"{run['run_id']}.json"
    print(json.dumps({"saved": str(out_file), "aggregates": run["aggregates"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
