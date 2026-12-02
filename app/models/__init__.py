"""SQLAlchemy models (architecture section 3).

Importing this package registers every model on ``Base.metadata``, which
is what alembic autogenerate and ``Base.metadata.create_all`` rely on.
"""

from app.models.base import Base, utc_now_iso
from app.models.chat_attachment import ChatAttachment
from app.models.chunk import Chunk
from app.models.conversation import Conversation
from app.models.index_build import IndexBuild
from app.models.job import Job
from app.models.message import Message
from app.models.note import Note
from app.models.project import Project
from app.models.settings import Setting
from app.models.source import Source
from app.models.user import User

__all__ = [
    "Base",
    "ChatAttachment",
    "Chunk",
    "Conversation",
    "IndexBuild",
    "Job",
    "Message",
    "Note",
    "Project",
    "Setting",
    "Source",
    "User",
    "utc_now_iso",
]
