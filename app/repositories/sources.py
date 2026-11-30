"""SourceRepository: owner-scoped source persistence (architecture §3, §11; roadmap 3.6)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Project, Source
from app.models.base import utc_now_iso
from app.providers.vectorstore.fts5 import delete_fts_by_source, delete_vec_by_source
from app.repositories.base import TenantScopedRepository


class SourceRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Source` rows."""

    model = Source
    tenant_column = Source.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list_by_project(self, project_id: int) -> list[Source]:
        """List sources in ``project_id`` belonging to the bound owner."""
        self._require_bound()
        stmt = (
            self._scoped(select(Source).where(Source.project_id == project_id))
            .order_by(Source.created_at.desc(), Source.id.desc())
        )
        return list(self._session.scalars(stmt))

    def get(self, source_id: int) -> Source | None:
        """Fetch one source belonging to the bound owner, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Source).where(Source.id == source_id))
        return self._session.scalar(stmt)

    def find_by_url_and_hash(
        self, project_id: int, normalized_url: str, content_sha256: str
    ) -> Source | None:
        """Find an existing source matching the locked URL dedupe key ``(url, content_sha256)``."""
        self._require_bound()
        stmt = self._scoped(
            select(Source).where(
                Source.project_id == project_id,
                Source.url == normalized_url,
                Source.content_sha256 == content_sha256,
            )
        )
        return self._session.scalar(stmt)

    def create(
        self,
        *,
        project_id: int,
        kind: str,
        title: str,
        url: str | None = None,
        retrieved_at: str | None = None,
        published_at: str | None = None,
        file_path: str | None = None,
        file_sha256: str = "",
        content_sha256: str = "",
        parser_version: str = "",
        status: str = "queued",
    ) -> Source:
        """Create a source after verifying ``project_id`` belongs to the bound owner."""
        self._require_bound()
        assert self._owner_id is not None
        project = self._session.scalar(
            select(Project).where(Project.id == project_id, Project.owner_id == self._owner_id)
        )
        if project is None:
            raise LookupError(f"Project {project_id} not found for owner {self._owner_id}")
        now = utc_now_iso()
        source = Source(
            project_id=project_id,
            owner_id=self._owner_id,
            kind=kind,
            title=title.strip() or "Untitled",
            url=url,
            retrieved_at=retrieved_at,
            published_at=published_at,
            file_path=file_path,
            file_sha256=file_sha256,
            content_sha256=content_sha256,
            parser_version=parser_version,
            active_index_version=None,
            status=status,
            created_at=now,
            updated_at=now,
        )
        self._session.add(source)
        self._session.flush()
        return source

    def update_status(
        self,
        source_id: int,
        status: str,
        *,
        error: str | None = None,
    ) -> Source | None:
        """Update a source's status/error within the bound tenant."""
        self._require_bound()
        source = self.get(source_id)
        if source is None:
            return None
        source.status = status
        source.error = error
        source.updated_at = utc_now_iso()
        self._session.flush()
        return source

    def delete(self, source_id: int) -> bool:
        """Delete a source owned by the bound tenant along with its FTS5/vec0 rows."""
        self._require_bound()
        source = self.get(source_id)
        if source is None:
            return False
        conn = self._session.connection()
        delete_fts_by_source(conn, source.id)
        delete_vec_by_source(conn, source.id)
        self._session.delete(source)
        self._session.flush()
        return True
