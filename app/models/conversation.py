"""Conversation model (architecture §3, §17 #4; roadmap 5.2)."""

from __future__ import annotations

from sqlalchemy import ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utc_now_iso


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    owner_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[int] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[str] = mapped_column(String(32), nullable=False, default=utc_now_iso)

    __table_args__ = (
        Index("ix_conversations_project_owner", "project_id", "owner_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<Conversation id={self.id} project_id={self.project_id} "
            f"owner_id={self.owner_id} title={self.title!r}>"
        )
