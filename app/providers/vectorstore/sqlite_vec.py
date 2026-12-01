"""SQLiteVecStore: sqlite-vec ``vec0`` VectorStore implementation (architecture §4; roadmap 3.6).

Calls ``conn.enable_load_extension(True)`` via :func:`app.db.vec.load_sqlite_vec`
and fails fast with :class:`SQLiteVecError` pointing to ``README -> Deployment``
if the interpreter's SQLite lacks loadable extension support.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from app.db.vec import SQLiteVecError, load_sqlite_vec, vec0_table_ddl, vec_table_name
from app.providers.embeddings.base import l2_normalize
from app.providers.vectorstore.base import VectorHit, VectorRecord

_ALLOWED_FILTER_KEYS: frozenset[str] = frozenset({"owner_id", "source_id", "index_version"})


def pack_vector_f32(vector: Sequence[float], expected_dim: int) -> bytes:
    """L2-normalize, verify dimension, and pack as little-endian float32 bytes."""
    normalized = l2_normalize(vector)
    if len(normalized) != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {len(normalized)}")
    return struct.pack(f"<{expected_dim}f", *normalized)


class SQLiteVecStore:
    """sqlite-vec cosine-distance vector store backed by a ``vec0`` virtual table."""

    def __init__(self, engine: Engine, dim: int, *, ensure_table: bool = True) -> None:
        self._engine = engine
        self._dim = dim
        self._table = vec_table_name(dim)
        self._ensure_ready(create_table=ensure_table)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def table_name(self) -> str:
        return self._table

    def _ensure_ready(self, *, create_table: bool = True) -> None:
        """Verify sqlite-vec loads (calling enable_load_extension) and optionally create vec0."""
        raw_conn = self._engine.raw_connection()
        try:
            dbapi_conn = getattr(raw_conn, "driver_connection", raw_conn)
            load_sqlite_vec(dbapi_conn)
        finally:
            raw_conn.close()

        if not create_table:
            return

        try:
            with self._engine.begin() as conn:
                conn.execute(text(vec0_table_ddl(self._dim)))
        except Exception as exc:
            raise SQLiteVecError(
                f"Failed to initialize vec0 table {self._table!r}: {exc}"
            ) from exc

    def _upsert_on_conn(self, conn: Connection, records: Sequence[VectorRecord]) -> None:
        conn.execute(text(vec0_table_ddl(self._dim)))
        delete_stmt = text(f"DELETE FROM {self._table} WHERE chunk_id = :cid")
        insert_stmt = text(
            f"INSERT INTO {self._table}("
            "chunk_id, embedding, source_id, owner_id, index_version"
            ") VALUES (:cid, :emb, :sid, :oid, :ver)"
        )
        for rec in records:
            blob = pack_vector_f32(rec.vector, self._dim)
            conn.execute(delete_stmt, {"cid": rec.chunk_id})
            conn.execute(
                insert_stmt,
                {
                    "cid": rec.chunk_id,
                    "emb": blob,
                    "sid": rec.source_id,
                    "oid": rec.owner_id,
                    "ver": rec.index_version,
                },
            )

    def upsert(
        self,
        records: Sequence[VectorRecord],
        *,
        conn: Connection | None = None,
    ) -> None:
        """Upsert L2-normalized vectors into ``vec0``."""
        if not records:
            return
        if conn is not None:
            self._upsert_on_conn(conn, records)
            return
        with self._engine.begin() as own_conn:
            self._upsert_on_conn(own_conn, records)

    def delete(
        self,
        ids: Sequence[int],
        *,
        conn: Connection | None = None,
    ) -> None:
        """Delete vectors by ``chunk_id``."""
        if not ids:
            return
        stmt = text(f"DELETE FROM {self._table} WHERE chunk_id = :cid")
        if conn is not None:
            for cid in ids:
                conn.execute(stmt, {"cid": cid})
            return
        with self._engine.begin() as own_conn:
            for cid in ids:
                own_conn.execute(stmt, {"cid": cid})

    def knn(
        self,
        vector: Sequence[float],
        k: int,
        *,
        filters: Mapping[str, object] | None = None,
        conn: Connection | None = None,
    ) -> list[VectorHit]:
        """Run cosine KNN search with optional metadata equality filters."""
        if k < 1:
            raise ValueError("k must be >= 1")
        query_blob = pack_vector_f32(vector, self._dim)
        clauses = ["embedding MATCH :query", "k = :k"]
        params: dict[str, object] = {"query": query_blob, "k": k}

        if filters:
            for key, value in filters.items():
                if key not in _ALLOWED_FILTER_KEYS:
                    raise ValueError(f"Unsupported vector filter key: {key!r}")
                clauses.append(f"{key} = :f_{key}")
                params[f"f_{key}"] = value

        sql = (
            f"SELECT chunk_id, distance FROM {self._table} "
            f"WHERE {' AND '.join(clauses)} "
            "ORDER BY distance ASC"
        )
        if conn is not None:
            rows = conn.execute(text(sql), params).fetchall()
        else:
            with self._engine.connect() as own_conn:
                rows = own_conn.execute(text(sql), params).fetchall()
        return [
            VectorHit(
                chunk_id=int(row[0]),
                distance=float(row[1]),
                score=1.0 - float(row[1]),
            )
            for row in rows
        ]

    def count(self) -> int:
        """Total number of indexed vectors in this ``vec0`` table."""
        with self._engine.connect() as conn:
            val = conn.execute(text(f"SELECT count(*) FROM {self._table}")).scalar()
        return int(val or 0)
