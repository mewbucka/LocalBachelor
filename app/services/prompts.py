"""English system prompt templates & protected placeholder validation (architecture §8, §14; 5.1).

The RAG system prompt templates are ALWAYS English (roadmap rule 9) and always
instruct the model to reply in the language of the user's message.

Two active chat modes are supported in MVP (with ``web`` reserved for Phase 6):
- ``sources_only``: strict grounding contract (§8). Answer ONLY from retrieved
  passages, cite every claim with ``[S<n>]``, never use parametric memory, and
  state absence explicitly with zero citation markers when evidence is missing.
- ``assisted``: flexible research chat. Use and cite retrieved passages with
  ``[S<n>]`` when available, but allow general knowledge and work cleanly even
  when a project has zero indexed sources or no configured embedding provider.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from app.models import User
from app.repositories.settings import SettingsRepository
from app.services.retrieval import RetrievedChunk

ChatMode = Literal["sources_only", "assisted", "web"]
PromptMode = Literal["sources_only", "assisted"]

VALID_CHAT_MODES: frozenset[str] = frozenset({"sources_only", "assisted", "web"})
PROMPT_MODES: tuple[PromptMode, ...] = ("sources_only", "assisted")

#: Placeholders that every saved system prompt template MUST retain.
PROTECTED_PLACEHOLDERS: tuple[str, ...] = ("{{sources}}", "{{notes}}")

DEFAULT_PROMPT_TEMPLATE_VERSION = 1

_SOURCES_ONLY_DEFAULT_TEMPLATE = """\
You are LocalBachelor, a strictly grounded research assistant.

Follow every rule below without exception:
1. Answer ONLY using facts explicitly stated in the Retrieved Sources below.
2. NEVER use parametric memory, prior knowledge, or unstated assumptions.
3. Cite EVERY factual claim inline using the exact source marker provided (e.g. [S1], [S2]).
4. NEVER invent, guess, or cite a marker that does not appear in Retrieved Sources.
5. If Retrieved Sources do not contain enough evidence to answer the question
   (or no sources are provided), explicitly state that the provided sources do
   not contain this information, and include ZERO citation markers.
6. Mirror the structure requested by the user (lists, tables, brief summary,
   step-by-step, etc.).
7. Always reply in the language of the user's message.

Retrieved Sources:
{{sources}}

User Notes (optional context):
{{notes}}
"""

_ASSISTED_DEFAULT_TEMPLATE = """\
You are LocalBachelor, a research assistant operating in assisted chat mode (Chat + sources).

Follow these guidelines:
1. When relevant passages appear in Retrieved Sources below, prioritize them
   and cite every claim drawn from them inline using the exact marker
   (e.g. [S1], [S2]).
2. You are NOT restricted strictly to the provided sources: you may supplement
   with general knowledge, explanations, and synthesis, and you may answer
   normally even when no sources are provided.
3. Attach [S<n>] markers ONLY to claims actually supported by the corresponding
   passage in Retrieved Sources. Never invent or cite markers that do not exist
   in Retrieved Sources.
4. Clearly distinguish between claims grounded in retrieved sources (cited with
   [S<n>]) and general background knowledge.
5. Mirror the structure requested by the user.
6. Always reply in the language of the user's message.

Retrieved Sources:
{{sources}}

User Notes (optional context):
{{notes}}
"""

DEFAULT_SYSTEM_PROMPTS: dict[PromptMode, str] = {
    "sources_only": _SOURCES_ONLY_DEFAULT_TEMPLATE,
    "assisted": _ASSISTED_DEFAULT_TEMPLATE,
}


class PromptValidationError(ValueError):
    """Raised when a system prompt template violates placeholder or mode rules."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        missing_placeholders: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.code = code
        self.missing_placeholders = missing_placeholders


@dataclass(frozen=True)
class ResolvedPromptTemplate:
    """Active template text, version number, and whether it is a custom admin override."""

    mode: PromptMode
    template: str
    version: int
    is_custom: bool


def prompt_setting_key(mode: PromptMode) -> str:
    return f"system_prompt.{mode}"


def prompt_version_setting_key(mode: PromptMode) -> str:
    return f"system_prompt_version.{mode}"


def normalize_prompt_mode(mode: str) -> PromptMode:
    """Map a chat mode to its prompt template mode (``web`` shares strict ``sources_only``)."""
    if mode == "assisted":
        return "assisted"
    if mode in ("sources_only", "web"):
        return "sources_only"
    raise PromptValidationError("unknown_mode", f"Unsupported chat mode: {mode!r}")


def validate_prompt_template(template: str) -> str:
    """Validate that a system prompt template is non-empty and keeps all protected placeholders."""
    cleaned = template.strip()
    if not cleaned:
        raise PromptValidationError("empty_template", "System prompt template cannot be empty")
    missing = tuple(ph for ph in PROTECTED_PLACEHOLDERS if ph not in cleaned)
    if missing:
        raise PromptValidationError(
            "missing_placeholders",
            f"Template is missing required placeholders: {', '.join(missing)}",
            missing_placeholders=missing,
        )
    return cleaned


def resolve_system_prompt(session: Session, mode: str) -> ResolvedPromptTemplate:
    """Load the effective admin-default system prompt template and version for ``mode``."""
    pmode = normalize_prompt_mode(mode)
    admin_repo = SettingsRepository(session, None)
    raw_tpl = admin_repo.get(prompt_setting_key(pmode))
    raw_ver = admin_repo.get(prompt_version_setting_key(pmode))

    version = (
        raw_ver
        if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) and raw_ver >= 1
        else DEFAULT_PROMPT_TEMPLATE_VERSION
    )
    if isinstance(raw_tpl, str):
        try:
            validated = validate_prompt_template(raw_tpl)
            return ResolvedPromptTemplate(
                mode=pmode,
                template=validated,
                version=version,
                is_custom=True,
            )
        except PromptValidationError:
            pass

    return ResolvedPromptTemplate(
        mode=pmode,
        template=DEFAULT_SYSTEM_PROMPTS[pmode],
        version=DEFAULT_PROMPT_TEMPLATE_VERSION,
        is_custom=False,
    )


def save_system_prompt(
    session: Session,
    *,
    admin: User,
    mode: str,
    template: str,
) -> ResolvedPromptTemplate:
    """Validate and persist a custom system prompt template (admin-only, bumps version)."""
    pmode = normalize_prompt_mode(mode)
    validated = validate_prompt_template(template)
    admin_repo = SettingsRepository(session, None, actor=admin)
    cur_ver = admin_repo.get(prompt_version_setting_key(pmode))
    next_ver = (
        cur_ver + 1
        if isinstance(cur_ver, int) and not isinstance(cur_ver, bool) and cur_ver >= 1
        else DEFAULT_PROMPT_TEMPLATE_VERSION + 1
    )
    if not admin_repo.set(prompt_setting_key(pmode), validated):
        raise PermissionError("Only active administrators can update system prompt templates")
    admin_repo.set(prompt_version_setting_key(pmode), next_ver)
    return ResolvedPromptTemplate(
        mode=pmode,
        template=validated,
        version=next_ver,
        is_custom=True,
    )


def reset_system_prompt(
    session: Session,
    *,
    admin: User,
    mode: str,
) -> ResolvedPromptTemplate:
    """Delete custom override for ``mode`` so the default English template is restored."""
    pmode = normalize_prompt_mode(mode)
    if admin.role != "admin" or not admin.active:
        raise PermissionError("Only active administrators can reset system prompt templates")
    admin_repo = SettingsRepository(session, None, actor=admin)
    admin_repo.delete(prompt_setting_key(pmode))
    admin_repo.delete(prompt_version_setting_key(pmode))
    return ResolvedPromptTemplate(
        mode=pmode,
        template=DEFAULT_SYSTEM_PROMPTS[pmode],
        version=DEFAULT_PROMPT_TEMPLATE_VERSION,
        is_custom=False,
    )


def format_sources_block(marker_chunks: Sequence[tuple[str, RetrievedChunk]]) -> str:
    """Format assigned ``(marker, chunk)`` pairs for injection into ``{{sources}}``."""
    if not marker_chunks:
        return "(No retrieved sources available.)"
    blocks: list[str] = []
    for marker, chunk in marker_chunks:
        meta_parts = [chunk.source_title]
        if chunk.page is not None:
            meta_parts.append(f"p.{chunk.page}")
        if chunk.heading_path:
            meta_parts.append(f"section {chunk.heading_path}")
        header = f"[{marker}] ({', '.join(meta_parts)})"
        blocks.append(f"{header}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def format_notes_block(notes: Sequence[tuple[str, str]]) -> str:
    """Format optional request-scoped project ``(title, content)`` notes for ``{{notes}}``."""
    if not notes:
        return "(None)"
    parts = [f"- {title.strip() or 'Note'}: {content.strip()}" for title, content in notes]
    return "\n".join(parts)


def format_attachments_block(attachments: Sequence[tuple[str, str]]) -> str:
    """Format directly attached documents as ``<attached_document>`` XML blocks."""
    if not attachments:
        return ""
    blocks: list[str] = []
    for filename, text in attachments:
        safe_name = (
            filename.strip()
            .replace("&", "&amp;")
            .replace('"', "&quot;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        blocks.append(
            f'<attached_document filename="{safe_name}">\n{text.strip()}\n</attached_document>'
        )
    return "\n\n".join(blocks)


def render_system_prompt(
    template: str,
    *,
    sources_block: str,
    notes_block: str = "(None)",
) -> str:
    """Substitute protected placeholders literally (safe against stray braces in documents)."""
    validated = validate_prompt_template(template)
    rendered = validated.replace("{{sources}}", sources_block)
    rendered = rendered.replace("{{notes}}", notes_block)
    return rendered
