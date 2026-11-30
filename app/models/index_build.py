"""IndexBuild model (architecture §3, §5, §7; roadmap 3.1)."""

from __future__ import annotations

from sqlalchemy import ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utc_now_iso


class IndexBuild(Base):
    __tablename__ = "index_builds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_id: Mapped[int] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    index_version: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_model_id: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding_prefix_query: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    embedding_prefix_passage: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    chunk_config_version: Mapped[int] = mapped_column(Integer, nullable=False)
    parser_version: Mapped[str] = mapped_column(String(64), nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    state: Mapped[str] = mapped_column(
        String(16), nullable=False, default="building", server_default="building"
    )
    created_at: Mapped[str] = mapped_column(String(32), default=utc_now_iso)
    finished_at: Mapped[str | None] = mapped_column(String(32), nullable=True)

    __table_args__ = (UniqueConstraint("source_id", "index_version"),)

    def __repr__(self) -> str:
        return (
            f"<IndexBuild id={self.id} source_id={self.source_id} "
            f"v={self.index_version} state={self.state!r}>"
        )
