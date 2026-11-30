"""FTS5 (unicode61) and sqlite-vec table helpers (architecture §3, §7; roadmap 3.6)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Connection

from app.db.vec import fts5_table_ddl

_VALID_VEC_TABLE_RE = re.compile(r"^chunks_vec(?:_d\d+)?$")


@dataclass(frozen=True)
class FtsRecord:
    """One FTS5 row mirroring a leaf chunk tagged with ``index_version``."""

    chunk_id: int
    source_id: int
    owner_id: int
    index_version: int
    heading_path: str
    text: str


def upsert_fts_rows(conn: Connection, records: Sequence[FtsRecord]) -> None:
    """Insert or replace FTS5 entries inside the caller's transaction."""
    if not records:
        return
    conn.execute(text(fts5_table_ddl()))
    for rec in records:
        conn.execute(
            text("DELETE FROM chunks_fts WHERE chunk_id = :cid"),
            {"cid": rec.chunk_id},
        )
        conn.execute(
            text(
                "INSERT INTO chunks_fts("
                "text, heading_path, chunk_id, source_id, owner_id, index_version"
                ") VALUES (:text, :heading_path, :chunk_id, :source_id, :owner_id, :index_version)"
            ),
            {
                "text": rec.text,
                "heading_path": rec.heading_path,
                "chunk_id": rec.chunk_id,
                "source_id": rec.source_id,
                "owner_id": rec.owner_id,
                "index_version": rec.index_version,
            },
        )


def delete_fts_by_source_version(conn: Connection, source_id: int, index_version: int) -> None:
    """Remove all FTS5 rows for a specific ``(source_id, index_version)``."""
    conn.execute(text(fts5_table_ddl()))
    conn.execute(
        text(
            "DELETE FROM chunks_fts "
            "WHERE source_id = :sid AND index_version = :ver"
        ),
        {"sid": source_id, "ver": index_version},
    )


def delete_fts_by_source(conn: Connection, source_id: int) -> None:
    """Remove all FTS5 rows for ``source_id`` across all versions."""
    conn.execute(text(fts5_table_ddl()))
    conn.execute(
        text("DELETE FROM chunks_fts WHERE source_id = :sid"),
        {"sid": source_id},
    )


def list_vec_tables(conn: Connection) -> list[str]:
    """Return every existing ``chunks_vec`` / ``chunks_vec_d*`` virtual table name."""
    rows = conn.execute(
        text(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND (name = 'chunks_vec' OR name LIKE 'chunks_vec_d%')"
        )
    ).fetchall()
    return [str(r[0]) for r in rows if _VALID_VEC_TABLE_RE.match(str(r[0]))]


def delete_vec_by_source_version(conn: Connection, source_id: int, index_version: int) -> None:
    """Delete vectors for ``(source_id, index_version)`` across every vec0 table."""
    for table in list_vec_tables(conn):
        conn.execute(
            text(f"DELETE FROM {table} WHERE source_id = :sid AND index_version = :ver"),
            {"sid": source_id, "ver": index_version},
        )


def delete_vec_by_source(conn: Connection, source_id: int) -> None:
    """Delete all vectors for ``source_id`` across every vec0 table."""
    for table in list_vec_tables(conn):
        conn.execute(
            text(f"DELETE FROM {table} WHERE source_id = :sid"),
            {"sid": source_id},
        )
