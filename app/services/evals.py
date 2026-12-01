"""Evaluation fixtures loader, anchor resolution, and metrics (architecture §16; roadmap 4.3)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import SecretsBox
from app.models import Chunk, Source
from app.providers.common import ConnectionStatus, estimate_tokens_fallback
from app.providers.embeddings.base import EmbeddingKind, EmbeddingProvider, l2_normalize
from app.repositories.sources import SourceRepository
from app.services.indexer import index_source

EVAL_SCHEMA_VERSION = 1
VALID_FIXTURE_TYPES: frozenset[str] = frozenset(
    {"exact_name", "paraphrase", "multi_source", "unanswerable"}
)
DEFAULT_DOCS_DIR = Path("evals/docs")
DEFAULT_FIXTURES_PATH = Path("evals/fixtures/sample_qa.json")

_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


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
        *,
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
