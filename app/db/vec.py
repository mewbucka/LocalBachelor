"""sqlite-vec extension loader and virtual table helpers (architecture §3, §4; roadmap 3.1, 3.6).

CPython's ``sqlite3`` disables loadable extensions by default; some distro
Python builds lack ``enable_load_extension`` entirely. :func:`load_sqlite_vec`
calls ``conn.enable_load_extension(True)``, loads the ``sqlite-vec`` extension
(or ``SQLITE_VEC_PATH`` fallback), and immediately re-disables extension
loading. If loading fails, it raises :class:`SQLiteVecError` pointing directly
to ``README -> Deployment`` (``scripts/probe_env.py``).
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

#: Default vector dimension for the initial ``chunks_vec`` table created by
#: migration 0003. Embeddings with a different dimension use a dimension-keyed
#: ``vec0`` table (``chunks_vec_d{dim}``) so active builds of one dimension can
#: keep serving reads while a rebuild with a new dimension runs alongside (§7).
DEFAULT_VEC_DIM = 768

_DEPLOYMENT_HINT = (
    "Run `.venv/bin/python scripts/probe_env.py` and see README -> Deployment "
    "(install `sqlite-vec` in the app venv or use a Python build with loadable "
    "SQLite extensions enabled)."
)


class SQLiteVecError(RuntimeError):
    """Raised when the sqlite-vec extension cannot be loaded or initialized."""


def vec_table_name(dim: int) -> str:
    """Return the validated ``vec0`` table name for ``dim``."""
    if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
        raise ValueError(f"embedding dimension must be a positive integer, got {dim!r}")
    if dim == DEFAULT_VEC_DIM:
        return "chunks_vec"
    return f"chunks_vec_d{dim}"


def load_sqlite_vec(conn: Any) -> None:
    """Enable loadable extensions on a raw ``sqlite3.Connection`` and load ``sqlite-vec``.

    Fails fast with :class:`SQLiteVecError` if the Python build lacks
    ``enable_load_extension`` or loading the extension fails.
    """
    enable_fn = getattr(conn, "enable_load_extension", None)
    if not callable(enable_fn):
        raise SQLiteVecError(
            "SQLite connection lacks enable_load_extension(); cannot load sqlite-vec. "
            + _DEPLOYMENT_HINT
        )

    try:
        enable_fn(True)
    except Exception as exc:
        raise SQLiteVecError(
            f"enable_load_extension(True) failed: {exc}. {_DEPLOYMENT_HINT}"
        ) from exc

    try:
        try:
            import sqlite_vec
        except ImportError:
            sqlite_vec = None

        if sqlite_vec is not None:
            sqlite_vec.load(conn)
        else:
            ext_path = os.environ.get("SQLITE_VEC_PATH")
            if not ext_path:
                raise SQLiteVecError(
                    "Python package 'sqlite-vec' is not installed and SQLITE_VEC_PATH "
                    f"is not set. {_DEPLOYMENT_HINT}"
                )
            conn.load_extension(ext_path)
    except SQLiteVecError:
        raise
    except Exception as exc:
        raise SQLiteVecError(
            f"Failed to load sqlite-vec extension: {exc}. {_DEPLOYMENT_HINT}"
        ) from exc
    finally:
        try:
            enable_fn(False)
        except Exception:
            pass


def fts5_table_ddl() -> str:
    """DDL for the FTS5 BM25 virtual table (architecture §3, §17 item 3)."""
    return (
        "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
        "text, "
        "heading_path, "
        "chunk_id UNINDEXED, "
        "source_id UNINDEXED, "
        "owner_id UNINDEXED, "
        "index_version UNINDEXED, "
        "tokenize='unicode61')"
    )


def vec0_table_ddl(dim: int = DEFAULT_VEC_DIM) -> str:
    """DDL for a cosine-distance ``vec0`` virtual table keyed by ``chunk_id``."""
    table = vec_table_name(dim)
    return (
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0("
        f"chunk_id INTEGER PRIMARY KEY, "
        f"embedding float[{dim}] distance_metric=cosine, "
        f"source_id INTEGER, "
        f"owner_id INTEGER, "
        f"index_version INTEGER)"
    )


def ensure_fts5_table(conn: sqlite3.Connection) -> None:
    conn.execute(fts5_table_ddl())


def ensure_vec_table(conn: sqlite3.Connection, dim: int = DEFAULT_VEC_DIM) -> str:
    table = vec_table_name(dim)
    conn.execute(vec0_table_ddl(dim))
    return table


def ensure_virtual_tables(engine: Engine, *, vec_dim: int = DEFAULT_VEC_DIM) -> None:
    """Ensure both ``chunks_fts`` (FTS5) and ``chunks_vec`` (vec0) exist on ``engine``."""
    with engine.begin() as conn:
        conn.execute(text(fts5_table_ddl()))
        conn.execute(text(vec0_table_ddl(vec_dim)))
