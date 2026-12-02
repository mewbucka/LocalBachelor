"""Source indexing & embedding pipeline (architecture §5, §6, §7; roadmap 3.6, 3.8).

CRITICAL CONCURRENCY INVARIANT:
SQLite WAL allows only one writer at a time. This pipeline NEVER holds an open
SQLite transaction (or even an open SQLAlchemy session) while making HTTP calls
to the embedding server:

1. **Stage A (short DB transaction, closed immediately):** load source metadata,
   resolve effective embedding + chunking config, allocate ``next_index_version``,
   insert ``IndexBuild(state="building")``, mark source ``indexing``, commit and
   close the session.
2. **Stage B (pure CPU + async HTTP, ZERO open DB connections):** read source
   bytes from ``data_dir``, parse via ``TextParser``, chunk via the heading-aware
   chunker using the embedding tokenizer, call ``EmbeddingProvider.embed()`` in
   batches (L2-normalized).
3. **Stage C (short atomic DB transaction):** insert ``chunks`` (parents first
   so ``parent_id`` links resolve), upsert L2-normalized vectors into ``vec0``
   and leaf texts into ``chunks_fts`` tagged with ``index_version``, and swap
   ``sources.active_index_version`` + ``index_builds.state`` atomically.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
from sqlalchemy import func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.secrets import SecretsBox
from app.core.settings_registry import (
    SETTING_SPECS,
    keys_in_section,
    resolve_effective_value,
)
from app.models import Chunk, IndexBuild, User
from app.models.base import utc_now_iso
from app.providers.embeddings.base import EmbeddingProvider, EmbeddingProviderError
from app.providers.factory import build_embedding_provider
from app.providers.vectorstore import (
    FtsRecord,
    SQLiteVecStore,
    VectorRecord,
    upsert_fts_rows,
)
from app.repositories.settings import (
    SettingsRepository,
    resolve_effective_provider_secret,
)
from app.repositories.sources import SourceRepository
from app.services.chunker import ChunkConfig, chunk_document
from app.services.extractors import ExtractionError, parse_document
from app.services.index_lifecycle import purge_build_rows
from app.services.worker import JobCancelledError, JobContext, JobFatalError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexResult:
    """Summary returned by :func:`index_source` on success."""

    source_id: int
    index_version: int
    chunk_count: int
    leaf_count: int
    embedding_dim: int


def resolve_user_embedding_provider(
    session: Session,
    owner_id: int,
    secrets: SecretsBox,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingProvider:
    """Build the effective ``EmbeddingProvider`` for ``owner_id`` (own -> admin -> default)."""
    user = session.get(User, owner_id)
    if user is None or not user.active:
        raise JobFatalError(f"Owner {owner_id} is missing or inactive")

    own_repo = SettingsRepository(session, owner_id, actor=user, secrets=secrets)
    admin_repo = SettingsRepository(session, None, actor=user, secrets=secrets)
    config: dict[str, object] = {}

    secret_keys: list[str] = []
    for key in keys_in_section("embeddings"):
        spec = SETTING_SPECS[key]
        if spec.secret:
            secret_keys.append(key)
            continue
        own = own_repo.get(key) if spec.scope == "personal" else None
        val, _ = resolve_effective_value(spec, own, admin_repo.get(key))
        config[key] = val

    emb_provider_id = str(
        config.get("embedding_provider") or SETTING_SPECS["embedding_provider"].default
    )
    for key in secret_keys:
        config[key] = resolve_effective_provider_secret(
            key, emb_provider_id, own_repo, admin_repo
        )

    return build_embedding_provider(config, transport=transport)


def _next_index_version(session: Session, source_id: int) -> int:
    max_ver = session.scalar(
        select(func.max(IndexBuild.index_version)).where(IndexBuild.source_id == source_id)
    )
    return int(max_ver or 0) + 1


def _resolve_source_bytes(data_dir: Path, source_file_path: str | None) -> bytes:
    if not source_file_path:
        raise JobFatalError("Source has no stored file_path to index")
    path = Path(source_file_path)
    if not path.is_absolute():
        path = data_dir / path
    if not path.is_file():
        raise JobFatalError(f"Stored source file not found: {source_file_path}")
    return path.read_bytes()


def _mark_build_abandoned(
    session_factory: sessionmaker[Session],
    *,
    source_id: int,
    owner_id: int,
    index_version: int,
    final_status: str,
    error: str | None,
) -> None:
    """Mark a failed/cancelled build ``abandoned`` without disturbing any active version."""
    session = session_factory()
    try:
        now = utc_now_iso()
        build = session.scalar(
            select(IndexBuild).where(
                IndexBuild.source_id == source_id,
                IndexBuild.index_version == index_version,
            )
        )
        if build is not None and build.state == "building":
            build.state = "abandoned"
            build.finished_at = now
        source = SourceRepository(session, owner_id).get(source_id)
        if source is not None:
            # Keep previously active version intact if one exists; otherwise reflect failure.
            if source.active_index_version is None:
                source.status = final_status
            else:
                source.status = "ready"
            source.error = error[:2000] if error else None
            source.updated_at = now
        # Immediately GC any partial rows written by this abandoned build (§7).
        if source is None or source.active_index_version != index_version:
            purge_build_rows(session, source_id, index_version)
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("failed to mark build abandoned", extra={"source_id": source_id})
    finally:
        session.close()


def index_source(
    *,
    engine: Engine,
    session_factory: sessionmaker[Session],
    data_dir: Path,
    secrets: SecretsBox,
    owner_id: int,
    source_id: int,
    embedding_provider: EmbeddingProvider | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    check_cancelled: Callable[[], None] | None = None,
    on_before_swap: Callable[[int, int], None] | None = None,
    on_progress: Callable[[str, int | None, int | None], None] | None = None,
) -> IndexResult:
    """Execute parse -> chunk -> batch embed -> vec0+FTS5 write -> atomic swap.

    Guarantees NO open SQLite write transaction during embedding HTTP calls.
    """
    def _report_progress(
        stage: str,
        current: int | None = None,
        total: int | None = None,
    ) -> None:
        if on_progress is not None:
            on_progress(stage, current, total)

    # --- Stage A: short DB read + create IndexBuild(state='building') -------
    session = session_factory()
    try:
        source = SourceRepository(session, owner_id).get(source_id)
        if source is None:
            raise JobFatalError(f"Source {source_id} not found for owner {owner_id}")

        provider = embedding_provider or resolve_user_embedding_provider(
            session, owner_id, secrets, transport=transport
        )
        chunk_config = ChunkConfig.from_settings(session)
        new_version = _next_index_version(session, source.id)

        source_file_path = source.file_path
        source_title = source.title
        source_url = source.url
        source_file_sha = source.file_sha256

        build = IndexBuild(
            source_id=source.id,
            index_version=new_version,
            embedding_model_id=provider.model_id,
            embedding_dim=provider.dim,
            embedding_prefix_query=provider.prefix_query,
            embedding_prefix_passage=provider.prefix_passage,
            chunk_config_version=chunk_config.version,
            parser_version=source.parser_version or "pending",
            file_sha256=source_file_sha,
            state="building",
            created_at=utc_now_iso(),
        )
        session.add(build)
        source.status = "indexing"
        source.error = None
        source.updated_at = utc_now_iso()
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        # CRITICAL: close session completely BEFORE any file I/O or HTTP calls!
        session.close()

    # --- Stage B: parse, chunk, and batch-embed with ZERO open DB tx --------
    try:
        if check_cancelled is not None:
            check_cancelled()

        _report_progress("extracting", 0, 1)
        raw_bytes = _resolve_source_bytes(data_dir, source_file_path)
        computed_sha = source_file_sha or hashlib.sha256(raw_bytes).hexdigest()
        filename_hint = Path(source_file_path).name if source_file_path else source_title
        parsed = parse_document(raw_bytes, filename=filename_hint, url=source_url)

        _report_progress("chunking", 0, 1)
        drafts = chunk_document(
            parsed,
            token_counter=provider.estimate_tokens,
            config=chunk_config,
        )
        if not drafts:
            raise JobFatalError("Chunker produced zero chunks")

        leaf_drafts = [d for d in drafts if not d.is_parent]
        if not leaf_drafts:
            raise JobFatalError("Chunker produced zero leaf chunks")

        if check_cancelled is not None:
            check_cancelled()

        # Batched HTTP calls to embedding provider — NO SQLite connection open
        # during HTTP! Progress is written in a quick separate transaction AFTER
        # each batch returns.
        total_leaves = len(leaf_drafts)
        raw_batch_size = getattr(provider, "_batch_size", 8)
        batch_size = (
            raw_batch_size
            if isinstance(raw_batch_size, int) and not isinstance(raw_batch_size, bool)
            and raw_batch_size >= 1
            else 8
        )
        _report_progress("embedding", 0, total_leaves)

        async def _embed_all_batches() -> list[list[float]]:
            collected: list[list[float]] = []
            for start in range(0, total_leaves, batch_size):
                if check_cancelled is not None:
                    check_cancelled()
                batch_texts = [d.text for d in leaf_drafts[start : start + batch_size]]
                batch_vecs = await provider.embed(batch_texts, kind="passage")
                collected.extend(batch_vecs)
                _report_progress("embedding", min(len(collected), total_leaves), total_leaves)
            return collected

        vectors = asyncio.run(_embed_all_batches())
        if len(vectors) != total_leaves:
            raise EmbeddingProviderError(
                "invalid_response",
                f"Expected {total_leaves} embeddings, got {len(vectors)}",
            )

        actual_dim = len(vectors[0])
        if check_cancelled is not None:
            check_cancelled()
    except JobCancelledError:
        _mark_build_abandoned(
            session_factory,
            source_id=source_id,
            owner_id=owner_id,
            index_version=new_version,
            final_status="cancelled",
            error="Cancelled",
        )
        raise
    except (ExtractionError, JobFatalError) as exc:
        _mark_build_abandoned(
            session_factory,
            source_id=source_id,
            owner_id=owner_id,
            index_version=new_version,
            final_status="failed",
            error=str(exc),
        )
        raise JobFatalError(str(exc)) from exc
    except EmbeddingProviderError as exc:
        _mark_build_abandoned(
            session_factory,
            source_id=source_id,
            owner_id=owner_id,
            index_version=new_version,
            final_status="failed",
            error=exc.message,
        )
        # Configuration / auth / dim mismatch errors are fatal; network/timeout retryable.
        if exc.code in ("not_configured", "auth_error", "dim_mismatch"):
            raise JobFatalError(exc.message) from exc
        raise
    except Exception as exc:
        _mark_build_abandoned(
            session_factory,
            source_id=source_id,
            owner_id=owner_id,
            index_version=new_version,
            final_status="failed",
            error=str(exc),
        )
        raise

    # Ensure vec0 table exists for actual_dim BEFORE entering Stage C write tx.
    _report_progress("indexing", 0, len(leaf_drafts))
    vec_store = SQLiteVecStore(engine, actual_dim)

    # --- Stage C: write chunks + vec0 + FTS5, then atomic swap --------------
    session = session_factory()
    try:
        source = SourceRepository(session, owner_id).get(source_id)
        if source is None:
            raise JobFatalError(f"Source {source_id} was deleted during indexing")

        # 1. Insert parent chunks first so their DB IDs are available for children.
        local_to_db_id: dict[int, int] = {}
        for draft in drafts:
            if draft.parent_local_id is not None:
                continue
            row = Chunk(
                source_id=source.id,
                owner_id=owner_id,
                parent_id=None,
                index_version=new_version,
                file_sha256=computed_sha,
                parser_version=parsed.parser_version,
                chunk_config_version=draft.chunk_config_version,
                embedding_model_id=provider.model_id,
                embedding_dim=actual_dim,
                lang=draft.lang,
                page=draft.page,
                char_start=draft.char_start,
                char_end=draft.char_end,
                token_count=draft.token_count,
                heading_path=draft.heading_path,
                text=draft.text,
            )
            session.add(row)
            session.flush()
            local_to_db_id[draft.local_id] = row.id

        # 2. Insert child chunks linked to their parent_id.
        for draft in drafts:
            if draft.parent_local_id is None:
                continue
            row = Chunk(
                source_id=source.id,
                owner_id=owner_id,
                parent_id=local_to_db_id[draft.parent_local_id],
                index_version=new_version,
                file_sha256=computed_sha,
                parser_version=parsed.parser_version,
                chunk_config_version=draft.chunk_config_version,
                embedding_model_id=provider.model_id,
                embedding_dim=actual_dim,
                lang=draft.lang,
                page=draft.page,
                char_start=draft.char_start,
                char_end=draft.char_end,
                token_count=draft.token_count,
                heading_path=draft.heading_path,
                text=draft.text,
            )
            session.add(row)
            session.flush()
            local_to_db_id[draft.local_id] = row.id

        # 3. Write L2-normalized vectors to vec0 and leaf chunks to FTS5.
        conn = session.connection()
        vec_records = [
            VectorRecord(
                chunk_id=local_to_db_id[draft.local_id],
                vector=vec,
                source_id=source.id,
                owner_id=owner_id,
                index_version=new_version,
            )
            for draft, vec in zip(leaf_drafts, vectors, strict=True)
        ]
        fts_records = [
            FtsRecord(
                chunk_id=local_to_db_id[draft.local_id],
                source_id=source.id,
                owner_id=owner_id,
                index_version=new_version,
                heading_path=draft.heading_path,
                text=draft.text,
            )
            for draft in leaf_drafts
        ]
        vec_store.upsert(vec_records, conn=conn)
        upsert_fts_rows(conn, fts_records)

        # Optional test hook to simulate mid-indexing interruption before swap.
        if on_before_swap is not None:
            session.commit()
            on_before_swap(source.id, new_version)
            # Re-open transaction for atomic swap.
            source = SourceRepository(session, owner_id).get(source_id)
            if source is None:
                raise JobFatalError(f"Source {source_id} was deleted during indexing")

        # 4. Atomic swap: retire old active build -> activate new build -> update read pointer.
        now = utc_now_iso()
        old_active_ver = source.active_index_version
        if old_active_ver is not None and old_active_ver != new_version:
            old_build = session.scalar(
                select(IndexBuild).where(
                    IndexBuild.source_id == source.id,
                    IndexBuild.index_version == old_active_ver,
                )
            )
            if old_build is not None and old_build.state == "active":
                old_build.state = "retired"

        new_build = session.scalar(
            select(IndexBuild).where(
                IndexBuild.source_id == source.id,
                IndexBuild.index_version == new_version,
            )
        )
        if new_build is not None:
            new_build.state = "active"
            new_build.embedding_dim = actual_dim
            new_build.parser_version = parsed.parser_version
            new_build.file_sha256 = computed_sha
            new_build.finished_at = now

        source.active_index_version = new_version
        source.parser_version = parsed.parser_version
        source.file_sha256 = computed_sha
        source.page_count = len(parsed.pages)
        if parsed.published_at and not source.published_at:
            source.published_at = parsed.published_at
        source.status = "ready"
        source.error = None
        source.updated_at = now

        session.commit()
        _report_progress("indexing", len(leaf_drafts), len(leaf_drafts))

        # Open Decision #5: immediately GC the retired version's bulk rows AFTER
        # the atomic swap commits, keeping the lightweight index_builds audit row.
        if old_active_ver is not None and old_active_ver != new_version:
            try:
                purge_build_rows(session, source.id, old_active_ver)
                session.commit()
            except Exception:
                session.rollback()
                logger.warning(
                    "deferred GC of retired build rows",
                    extra={"source_id": source.id, "retired_version": old_active_ver},
                )

        return IndexResult(
            source_id=source.id,
            index_version=new_version,
            chunk_count=len(drafts),
            leaf_count=len(leaf_drafts),
            embedding_dim=actual_dim,
        )
    except Exception:
        session.rollback()
        _mark_build_abandoned(
            session_factory,
            source_id=source_id,
            owner_id=owner_id,
            index_version=new_version,
            final_status="failed",
            error="Indexing interrupted before atomic swap",
        )
        raise
    finally:
        session.close()


def make_source_index_handler(
    *,
    engine: Engine,
    session_factory: sessionmaker[Session],
    data_dir: Path,
    secrets: SecretsBox,
    get_transport: Callable[[], httpx.AsyncBaseTransport | None] | None = None,
) -> Callable[[JobContext], None]:
    """Create the ``source.index`` worker handler bound to app resources."""

    def _handle(ctx: JobContext) -> None:
        source_id = ctx.payload.get("source_id")
        if isinstance(source_id, bool) or not isinstance(source_id, int):
            raise JobFatalError("source.index job requires integer source_id")
        transport = get_transport() if get_transport is not None else None
        index_source(
            engine=engine,
            session_factory=session_factory,
            data_dir=data_dir,
            secrets=secrets,
            owner_id=ctx.owner_id,
            source_id=source_id,
            transport=transport,
            check_cancelled=ctx.check_cancelled,
            on_progress=ctx.update_progress,
        )

    return _handle
