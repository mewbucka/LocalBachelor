"""VectorStore protocol and SQLiteVecStore implementation (architecture §4; roadmap 3.6)."""

from app.providers.vectorstore.base import VectorHit, VectorRecord, VectorStore
from app.providers.vectorstore.fts5 import (
    FtsRecord,
    delete_fts_by_source,
    delete_fts_by_source_version,
    delete_vec_by_source,
    delete_vec_by_source_version,
    list_vec_tables,
    upsert_fts_rows,
)
from app.providers.vectorstore.sqlite_vec import SQLiteVecStore, pack_vector_f32

__all__ = [
    "FtsRecord",
    "SQLiteVecStore",
    "VectorHit",
    "VectorRecord",
    "VectorStore",
    "delete_fts_by_source",
    "delete_fts_by_source_version",
    "delete_vec_by_source",
    "delete_vec_by_source_version",
    "list_vec_tables",
    "pack_vector_f32",
    "upsert_fts_rows",
]
