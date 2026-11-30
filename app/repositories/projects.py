"""ProjectRepository: owner-scoped project persistence (architecture §3, §11; roadmap 3.2).

Every query routes through :meth:`TenantScopedRepository._scoped` on an
``owner_id``-bound repository instance. Even administrators cannot read,
rename, or delete another user's projects (architecture §11).
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Project
from app.repositories.base import TenantScopedRepository

MAX_PROJECT_NAME_LENGTH = 200


def _clean_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or len(cleaned) > MAX_PROJECT_NAME_LENGTH:
        raise ValueError(f"project name must be 1..{MAX_PROJECT_NAME_LENGTH} characters")
    return cleaned


class ProjectRepository(TenantScopedRepository):
    """Owner-scoped repository for :class:`Project` rows."""

    model = Project
    tenant_column = Project.owner_id

    def __init__(self, session: Session, owner_id: int | None) -> None:
        super().__init__(session, owner_id)

    def list(self) -> list[Project]:
        """List all projects belonging to the bound owner (newest first)."""
        self._require_bound()
        stmt = self._scoped(select(Project)).order_by(Project.created_at.desc(), Project.id.desc())
        return list(self._session.scalars(stmt))

    def get(self, project_id: int) -> Project | None:
        """Fetch one project belonging to the bound owner, else ``None``."""
        self._require_bound()
        stmt = self._scoped(select(Project).where(Project.id == project_id))
        return self._session.scalar(stmt)

    def create(self, name: str) -> Project:
        """Create a new project owned by the bound tenant."""
        self._require_bound()
        assert self._owner_id is not None
        cleaned = _clean_name(name)
        project = Project(owner_id=self._owner_id, name=cleaned)
        self._session.add(project)
        self._session.flush()
        return project

    def rename(self, project_id: int, name: str) -> Project | None:
        """Rename a project owned by the bound tenant; ``None`` if not found."""
        self._require_bound()
        cleaned = _clean_name(name)
        project = self.get(project_id)
        if project is None:
            return None
        project.name = cleaned
        self._session.flush()
        return project

    def delete(self, project_id: int) -> bool:
        """Delete a project owned by the bound tenant; ``False`` if not found."""
        self._require_bound()
        project = self.get(project_id)
        if project is None:
            return False
        self._session.delete(project)
        self._session.flush()
        return True
