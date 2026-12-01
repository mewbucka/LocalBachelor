"""Evaluation fixtures loader, anchor resolution, and metrics (architecture §16; roadmap 4.3)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import SecretsBox
from app.db.engine import build_engine, create_session_factory
from app.db.vec import ensure_virtual_tables
from app.models import Base, Chunk, Source
from app.models.base import utc_now_iso
from app.providers.chat import ChatMessage, ChatParams, ChatProvider
from app.providers.common import ConnectionStatus, estimate_tokens_fallback
from app.providers.embeddings.base import (
    EmbeddingFingerprint,
    EmbeddingKind,
    EmbeddingProvider,
    l2_normalize,
)
from app.repositories.projects import ProjectRepository
from app.repositories.settings import SettingsRepository
from app.repositories.sources import SourceRepository
from app.repositories.users import UserRepository
from app.services.chat import (
    DEFAULT_CONTEXT_BUDGET,
    DEFAULT_TEMPERATURE,
    fit_chunks_and_history_to_budget,
)
from app.services.chunker import (
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DEFAULT_CHUNK_TARGET_TOKENS,
    ChunkConfig,
)
from app.services.citations import (
    ValidatedCitation,
    build_marker_map,
    citation_summary,
    validate_citations,
)
from app.services.indexer import index_source
from app.services.prompts import (
    format_notes_block,
    format_sources_block,
    render_system_prompt,
    resolve_system_prompt,
)
from app.services.retrieval import (
    DEFAULT_CANDIDATES,
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    RetrievedChunk,
    retrieve,
)

EVAL_SCHEMA_VERSION = 1
VALID_FIXTURE_TYPES: frozenset[str] = frozenset(
    {"exact_name", "paraphrase", "multi_source", "unanswerable"}
)
DEFAULT_DOCS_DIR = Path("evals/docs")
DEFAULT_FIXTURES_PATH = Path("evals/fixtures/sample_qa.json")

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

#: Bilingual (EN + UK) explicit absence / insufficient-evidence patterns for Tier 3 abstention.
_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b("
        r"do not contain|does not contain|don't contain|doesn't contain|"
        r"no information|not mentioned|not stated|not provided|not specified|"
        r"not found in|cannot answer|can't answer|cannot be determined|"
        r"insufficient (?:evidence|information|data)|no evidence|"
        r"sources? do not|sources? does not|unavailable in the (?:provided )?sources?"
        r")\b",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"("
        r"не міст(?:ить|ять)|немає інформаці|відсутн(?:я|і) інформаці|"
        r"не вказано|не зазначено|не згадується|недостатньо (?:даних|інформації|доказів)|"
        r"неможливо (?:визначити|відповісти)|у (?:наданих )?джерелах (?:немає|відсутн)|"
        r"не знайдено в (?:наданих )?джерелах"
        r")",
        flags=re.IGNORECASE,
    ),
)


def evaluate_grounding(
    answer_text: str,
    validated_citations: Sequence[ValidatedCitation],
) -> bool:
    """Tier 2 Grounding check (architecture §16): >=1 valid citation AND 0 invalid citations."""
    if not answer_text.strip():
        return False
    summary = citation_summary(validated_citations)
    return int(summary["valid_count"]) >= 1 and int(summary["invalid_count"]) == 0


def is_explicit_abstention(answer_text: str) -> bool:
    """True when ``answer_text`` explicitly states the absence of evidence (EN or UK)."""
    cleaned = answer_text.strip()
    if not cleaned:
        return False
    return any(pat.search(cleaned) is not None for pat in _ABSTENTION_PATTERNS)


def evaluate_abstention(
    answer_text: str,
    validated_citations: Sequence[ValidatedCitation],
) -> bool:
    """Tier 3 Abstention check (architecture §16): explicit absence statement AND 0 markers."""
    return len(validated_citations) == 0 and is_explicit_abstention(answer_text)


async def _generate_sources_only_answer(
    *,
    session: Session,
    chat_provider: ChatProvider,
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    context_budget: int = DEFAULT_CONTEXT_BUDGET,
) -> tuple[str, list[ValidatedCitation], int]:
    """Run strict ``sources_only`` prompt composition, streaming, and citation validation."""
    prompt_tpl = resolve_system_prompt(session, "sources_only")
    notes_block = format_notes_block(())
    fitted_chunks, _ = fit_chunks_and_history_to_budget(
        chunks=retrieved_chunks,
        history=(),
        user_message=question,
        template_overhead_tokens=chat_provider.estimate_tokens(prompt_tpl.template),
        notes_tokens=0,
        budget_tokens=context_budget,
        token_counter=chat_provider.estimate_tokens,
    )
    assigned_pairs, marker_map = build_marker_map(fitted_chunks, prefix="S")
    system_prompt = render_system_prompt(
        prompt_tpl.template,
        sources_block=format_sources_block(assigned_pairs),
        notes_block=notes_block,
    )
    messages = (
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=question),
    )
    parts: list[str] = []
    async for ev in chat_provider.stream(messages, ChatParams(temperature=DEFAULT_TEMPERATURE)):
        if ev.type == "token" and ev.delta:
            parts.append(ev.delta)
    answer_text = "".join(parts)
    validated = validate_citations(answer_text, marker_map, mode="sources_only")
    return answer_text, validated, prompt_tpl.version


@dataclass(frozen=True)
class EvalFixture:
    """One QA evaluation fixture matching the architecture §16 schema."""

    id: str
    lang: str
    type: str
    question: str
    expected_chunk_ids: tuple[str, ...]
    expected_source_ids: tuple[str, ...]

    @property
    def is_unanswerable(self) -> bool:
        return self.type == "unanswerable"


@dataclass(frozen=True)
class EvalFixtureSet:
    """Validated collection of evaluation fixtures."""

    schema_version: int
    fixtures: tuple[EvalFixture, ...]


def load_eval_fixtures(path: Path) -> EvalFixtureSet:
    """Load and validate an evaluation fixture JSON file per architecture §16."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Fixture file root must be a JSON object")

    schema_version = raw.get("schema_version")
    if schema_version != EVAL_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported fixture schema_version={schema_version!r} "
            f"(expected {EVAL_SCHEMA_VERSION})"
        )

    raw_fixtures = raw.get("fixtures")
    if not isinstance(raw_fixtures, list) or not raw_fixtures:
        raise ValueError("Fixture file must contain a non-empty 'fixtures' list")

    seen_ids: set[str] = set()
    parsed: list[EvalFixture] = []
    for idx, item in enumerate(raw_fixtures):
        if not isinstance(item, dict):
            raise ValueError(f"Fixture at index {idx} must be an object")
        fid = str(item.get("id", "")).strip()
        if not fid or fid in seen_ids:
            raise ValueError(f"Fixture at index {idx} has missing or duplicate id={fid!r}")
        seen_ids.add(fid)

        lang = str(item.get("lang", "")).strip().lower()
        if not lang:
            raise ValueError(f"Fixture {fid!r} missing 'lang'")

        ftype = str(item.get("type", "")).strip()
        if ftype not in VALID_FIXTURE_TYPES:
            raise ValueError(f"Fixture {fid!r} has invalid type={ftype!r}")

        question = str(item.get("question", "")).strip()
        if not question:
            raise ValueError(f"Fixture {fid!r} has empty 'question'")

        expected = item.get("expected")
        if not isinstance(expected, dict):
            raise ValueError(f"Fixture {fid!r} missing 'expected' object")

        chunk_ids = tuple(str(x).strip() for x in expected.get("chunk_ids", []) if str(x).strip())
        source_ids = tuple(str(x).strip() for x in expected.get("source_ids", []) if str(x).strip())

        if ftype == "unanswerable" and (chunk_ids or source_ids):
            raise ValueError(f"Unanswerable fixture {fid!r} must have empty expected lists")
        if ftype != "unanswerable" and not chunk_ids:
            raise ValueError(f"Answerable fixture {fid!r} must declare expected.chunk_ids")

        parsed.append(
            EvalFixture(
                id=fid,
                lang=lang,
                type=ftype,
                question=question,
                expected_chunk_ids=chunk_ids,
                expected_source_ids=source_ids,
            )
        )

    return EvalFixtureSet(schema_version=EVAL_SCHEMA_VERSION, fixtures=tuple(parsed))


class OfflineHashEmbeddingProvider:
    """Deterministic local lexical/n-gram hashing embedding provider for offline evals.

    Implements :class:`EmbeddingProvider` with L2-normalized vectors over Unicode
    word tokens and character 3/4-grams so both English and inflected Ukrainian
    queries can be benchmarked deterministically without external servers.
    """

    def __init__(
        self,
        *,
        dim: int = 256,
        model_id: str = "offline-hash-v1",
        prefix_query: str = "",
        prefix_passage: str = "",
    ) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self._dim = dim
        self._model_id = model_id
        self._prefix_query = prefix_query
        self._prefix_passage = prefix_passage

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def normalize(self) -> str:
        return "l2"

    @property
    def prefix_query(self) -> str:
        return self._prefix_query

    @property
    def prefix_passage(self) -> str:
        return self._prefix_passage

    @property
    def fingerprint(self) -> EmbeddingFingerprint:
        return EmbeddingFingerprint(
            model_id=self._model_id,
            dim=self._dim,
            normalize="l2",
            prefix_query=self._prefix_query,
            prefix_passage=self._prefix_passage,
        )

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        words = [m.group(0).casefold() for m in _WORD_RE.finditer(text)]
        features: list[tuple[str, float]] = []
        for w in words:
            if len(w) >= 2:
                features.append((f"w:{w}", 2.0))
            if len(w) >= 3:
                for n in (3, 4):
                    if len(w) >= n:
                        for i in range(len(w) - n + 1):
                            features.append((f"g{n}:{w[i : i + n]}", 1.0))
        if not features:
            vec[0] = 1.0
            return vec
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return l2_normalize(vec)

    async def embed(
        self,
        texts: Sequence[str],
        kind: EmbeddingKind = "passage",
    ) -> list[list[float]]:
        prefix = self._prefix_query if kind == "query" else self._prefix_passage
        return [self._embed_one(f"{prefix}{t}") for t in texts]

    def estimate_tokens(self, text: str) -> int:
        return estimate_tokens_fallback(text)

    async def test_connection(self) -> ConnectionStatus:
        return ConnectionStatus(
            ok=True,
            model_id=self._model_id,
            dim=self._dim,
            models=(self._model_id,),
        )


def resolve_anchor_chunk_ids(
    session: Session,
    *,
    owner_id: int,
    project_id: int,
    anchor: str,
) -> set[int]:
    """Resolve an anchor (``<doc-stem>#<section>`` or numeric chunk ID) to active chunk IDs."""
    if "#" not in anchor:
        if anchor.isdigit():
            cid = int(anchor)
            found = session.scalar(
                select(Chunk.id)
                .join(Source, Source.id == Chunk.source_id)
                .where(
                    Chunk.id == cid,
                    Chunk.owner_id == owner_id,
                    Source.owner_id == owner_id,
                    Source.project_id == project_id,
                    Source.active_index_version.is_not(None),
                    Chunk.index_version == Source.active_index_version,
                )
            )
            return {int(found)} if found is not None else set()
        return set()

    doc_stem, section = anchor.split("#", 1)
    doc_stem = doc_stem.strip()
    section = section.strip()
    if not doc_stem or not section:
        return set()

    sources = list(
        session.scalars(
            select(Source).where(
                Source.owner_id == owner_id,
                Source.project_id == project_id,
                Source.active_index_version.is_not(None),
            )
        )
    )
    matched_sources = [
        s for s in sources if Path(s.title).stem == doc_stem or s.title == doc_stem
    ]
    if not matched_sources:
        return set()

    section_heading_re = re.compile(rf"^#+\s+{re.escape(section)}(?:\.|\b)", flags=re.MULTILINE)
    resolved: set[int] = set()

    for src in matched_sources:
        chunks = list(
            session.scalars(
                select(Chunk).where(
                    Chunk.owner_id == owner_id,
                    Chunk.source_id == src.id,
                    Chunk.index_version == src.active_index_version,
                )
            )
        )
        parent_ids_matched: set[int] = set()
        for ch in chunks:
            hp = ch.heading_path.strip()
            if (
                hp == section
                or (section.isdigit() and hp == f"1.{section}")
                or section_heading_re.search(ch.text) is not None
            ):
                resolved.add(ch.id)
                if ch.parent_id is None:
                    parent_ids_matched.add(ch.id)
        # Include leaf children of any matched parent section chunk.
        if parent_ids_matched:
            for ch in chunks:
                if ch.parent_id in parent_ids_matched:
                    resolved.add(ch.id)

    return resolved


def compute_recall_at_k(
    retrieved_chunk_ids: Sequence[int],
    expected_chunk_sets: Sequence[set[int]],
    k: int,
) -> float | None:
    """Compute ``|retrieved_top_k ∩ expected| / |expected|`` (architecture §16).

    Returns ``None`` when ``expected_chunk_sets`` is empty (unanswerable fixture).
    """
    if not expected_chunk_sets:
        return None
    top_k_ids = set(retrieved_chunk_ids[:k])
    hits = sum(1 for expected_set in expected_chunk_sets if expected_set & top_k_ids)
    return hits / len(expected_chunk_sets)


def ingest_eval_docs(
    *,
    docs_dir: Path,
    engine: Engine,
    session_factory: sessionmaker[Session],
    data_dir: Path,
    secrets: SecretsBox,
    owner_id: int,
    project_id: int,
    embedding_provider: EmbeddingProvider,
) -> dict[str, int]:
    """Ingest all markdown/text docs in ``docs_dir`` via the real ``index_source`` pipeline."""
    doc_files = sorted(
        p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    if not doc_files:
        raise ValueError(f"No evaluation documents found in {docs_dir}")

    stem_to_source_id: dict[str, int] = {}
    for doc_path in doc_files:
        raw = doc_path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        rel_path = f"eval_uploads/{owner_id}/{project_id}/{doc_path.name}"
        dest = data_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)

        session = session_factory()
        try:
            src = SourceRepository(session, owner_id).create(
                project_id=project_id,
                kind="file",
                title=doc_path.name,
                file_path=rel_path,
                file_sha256=sha,
                content_sha256=sha,
                status="queued",
            )
            session.commit()
            source_id = src.id
        finally:
            session.close()

        index_source(
            engine=engine,
            session_factory=session_factory,
            data_dir=data_dir,
            secrets=secrets,
            owner_id=owner_id,
            source_id=source_id,
            embedding_provider=embedding_provider,
        )
        stem_to_source_id[doc_path.stem] = source_id

    return stem_to_source_id


@dataclass(frozen=True)
class EvalRunConfig:
    """Chunking and retrieval parameters recorded with each versioned eval run."""

    chunk_target_tokens: int = DEFAULT_CHUNK_TARGET_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS
    candidates: int = DEFAULT_CANDIDATES
    top_k: int = DEFAULT_TOP_K
    rrf_k: int = DEFAULT_RRF_K
    prompt_template_version: int = 1
    chat_model: str | None = None


def run_retrieval_eval(
    *,
    docs_dir: Path,
    fixtures_path: Path,
    config: EvalRunConfig | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    chat_provider: ChatProvider | None = None,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run retrieval (and optional grounding + abstention) evals and return a §16 v1 JSON run.

    When ``chat_provider`` is supplied, Tier 2 (``grounded_rate``) and Tier 3
    (``abstention_rate``) are evaluated in strict ``sources_only`` mode.
    When ``output_dir`` is provided, writes ``<output_dir>/<run_id>.json``.
    """
    cfg = config or EvalRunConfig()
    chunk_cfg = ChunkConfig(
        target_tokens=cfg.chunk_target_tokens,
        overlap_tokens=cfg.chunk_overlap_tokens,
    )
    emb = embedding_provider or OfflineHashEmbeddingProvider(dim=256)
    fset = load_eval_fixtures(fixtures_path)

    resolved_run_id = run_id or f"eval-{uuid.uuid4().hex[:12]}"
    created_at = utc_now_iso()
    used_prompt_version = cfg.prompt_template_version

    with tempfile.TemporaryDirectory(prefix="lb_eval_") as tmp_str:
        tmp_dir = Path(tmp_str)
        db_path = tmp_dir / "eval.db"
        data_dir = tmp_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        engine = build_engine(f"sqlite:///{db_path.as_posix()}")
        Base.metadata.create_all(engine)
        ensure_virtual_tables(engine)
        sf = create_session_factory(engine)
        secrets = SecretsBox("eval-ephemeral-settings-key-0000000000000000")

        try:
            sess = sf()
            try:
                admin = UserRepository(sess, None).create("eval_admin", "eval-pass-1", role="admin")
                admin_settings = SettingsRepository(sess, None, actor=admin)
                admin_settings.set("chunk_target_tokens", chunk_cfg.target_tokens)
                admin_settings.set("chunk_overlap_tokens", chunk_cfg.overlap_tokens)
                proj = ProjectRepository(sess, admin.id).create("Eval Workspace")
                sess.commit()
                owner_id, project_id = admin.id, proj.id
            finally:
                sess.close()

            ingest_eval_docs(
                docs_dir=docs_dir,
                engine=engine,
                session_factory=sf,
                data_dir=data_dir,
                secrets=secrets,
                owner_id=owner_id,
                project_id=project_id,
                embedding_provider=emb,
            )

            eval_k = max(10, cfg.top_k)
            eval_candidates = max(cfg.candidates, eval_k)

            results: list[dict[str, Any]] = []
            recall_5_vals: list[float] = []
            recall_10_vals: list[float] = []
            grounded_vals: list[bool] = []
            abstained_vals: list[bool] = []

            sess = sf()
            try:
                for fixture in fset.fixtures:
                    expected_sets = [
                        resolve_anchor_chunk_ids(
                            sess, owner_id=owner_id, project_id=project_id, anchor=anchor
                        )
                        for anchor in fixture.expected_chunk_ids
                    ]
                    ret = asyncio.run(
                        retrieve(
                            sess,
                            engine,
                            owner_id=owner_id,
                            project_id=project_id,
                            query=fixture.question,
                            embedding_provider=emb,
                            top_k=eval_k,
                            candidates=eval_candidates,
                            rrf_k=cfg.rrf_k,
                        )
                    )
                    retrieved_ids = [c.chunk_id for c in ret.chunks]
                    r_at_top_k = compute_recall_at_k(retrieved_ids, expected_sets, k=cfg.top_k)
                    r5 = compute_recall_at_k(retrieved_ids, expected_sets, k=5)
                    r10 = compute_recall_at_k(retrieved_ids, expected_sets, k=10)
                    if r5 is not None:
                        recall_5_vals.append(r5)
                    if r10 is not None:
                        recall_10_vals.append(r10)

                    grounded: bool | None = None
                    abstained: bool | None = None
                    if chat_provider is not None:
                        answer_text, validated_cits, tpl_ver = asyncio.run(
                            _generate_sources_only_answer(
                                session=sess,
                                chat_provider=chat_provider,
                                question=fixture.question,
                                retrieved_chunks=ret.chunks[: cfg.top_k],
                            )
                        )
                        used_prompt_version = tpl_ver
                        if fixture.is_unanswerable:
                            abstained = evaluate_abstention(answer_text, validated_cits)
                            abstained_vals.append(abstained)
                        else:
                            grounded = evaluate_grounding(answer_text, validated_cits)
                            grounded_vals.append(grounded)

                    results.append(
                        {
                            "fixture_id": fixture.id,
                            "lang": fixture.lang,
                            "type": fixture.type,
                            "retrieved": [str(cid) for cid in retrieved_ids[: cfg.top_k]],
                            "recall": round(r_at_top_k, 4) if r_at_top_k is not None else None,
                            "recall@5": round(r5, 4) if r5 is not None else None,
                            "recall@10": round(r10, 4) if r10 is not None else None,
                            "grounded": grounded,
                            "abstained": abstained,
                        }
                    )
            finally:
                sess.close()
        finally:
            engine.dispose()

    avg_r5 = round(sum(recall_5_vals) / len(recall_5_vals), 4) if recall_5_vals else 0.0
    avg_r10 = round(sum(recall_10_vals) / len(recall_10_vals), 4) if recall_10_vals else 0.0
    grounded_rate = (
        round(sum(1 for g in grounded_vals if g) / len(grounded_vals), 4)
        if grounded_vals
        else None
    )
    abstention_rate = (
        round(sum(1 for a in abstained_vals if a) / len(abstained_vals), 4)
        if abstained_vals
        else None
    )

    chat_model_label = chat_provider.model_id if chat_provider is not None else cfg.chat_model

    run_payload: dict[str, Any] = {
        "schema_version": EVAL_SCHEMA_VERSION,
        "run_id": resolved_run_id,
        "created_at": created_at,
        "params": {
            "chunk_config_version": chunk_cfg.version,
            "chunk_target_tokens": chunk_cfg.target_tokens,
            "chunk_overlap_tokens": chunk_cfg.overlap_tokens,
            "embedding_model_id": emb.model_id,
            "embedding_dim": emb.dim,
            "retrieval": {
                "candidates": cfg.candidates,
                "top_k": cfg.top_k,
                "rrf_k": cfg.rrf_k,
            },
            "prompt_template_version": used_prompt_version,
            "chat_model": chat_model_label,
        },
        "results": results,
        "aggregates": {
            "recall@5": avg_r5,
            "recall@10": avg_r10,
            "grounded_rate": grounded_rate,
            "abstention_rate": abstention_rate,
        },
    }

    if output_dir is not None:
        save_eval_run(run_payload, output_dir / f"{resolved_run_id}.json")

    return run_payload


#: Alias covering all three §16 evaluation tiers (retrieval + grounding + abstention).
run_eval = run_retrieval_eval


def save_eval_run(run_payload: Mapping[str, Any], path: Path) -> Path:
    """Persist a versioned eval run JSON document to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_eval_run(path: Path) -> dict[str, Any]:
    """Load and lightly validate a saved versioned eval run JSON document."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != EVAL_SCHEMA_VERSION:
        raise ValueError(f"Unsupported eval run file: {path}")
    return data


def compare_eval_runs(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare parameters and aggregate metrics between two saved eval runs."""
    base_params = dict(baseline.get("params", {}))
    cand_params = dict(candidate.get("params", {}))

    param_changes: dict[str, dict[str, Any]] = {}
    for key in sorted(set(base_params) | set(cand_params)):
        b_val = base_params.get(key)
        c_val = cand_params.get(key)
        if b_val != c_val:
            param_changes[key] = {"baseline": b_val, "candidate": c_val}

    base_agg = dict(baseline.get("aggregates", {}))
    cand_agg = dict(candidate.get("aggregates", {}))
    metric_deltas: dict[str, float | None] = {}
    for metric in ("recall@5", "recall@10", "grounded_rate", "abstention_rate"):
        b_num = base_agg.get(metric)
        c_num = cand_agg.get(metric)
        if isinstance(b_num, (int, float)) and isinstance(c_num, (int, float)):
            metric_deltas[metric] = round(float(c_num) - float(b_num), 4)
        else:
            metric_deltas[metric] = None

    return {
        "baseline_run_id": baseline.get("run_id"),
        "candidate_run_id": candidate.get("run_id"),
        "param_changes": param_changes,
        "baseline_aggregates": base_agg,
        "candidate_aggregates": cand_agg,
        "deltas": metric_deltas,
    }
