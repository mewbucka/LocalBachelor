"""ChatProvider protocol and data types (architecture §4; roadmap 2.3)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from app.providers.common import ConnectionStatus

ChatRole = Literal["system", "user", "assistant"]
StreamEventType = Literal["token", "reasoning", "finish"]


@dataclass(frozen=True)
class ChatMessage:
    """A single message in a chat completion request."""

    role: ChatRole
    content: str


@dataclass(frozen=True)
class ChatParams:
    """Optional generation parameters forwarded to the chat provider."""

    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: tuple[str, ...] | None = None


@dataclass(frozen=True)
class StreamEvent:
    """One event emitted by :meth:`ChatProvider.stream` (architecture §4).

    - ``type == "token"``: ``delta`` carries the incremental assistant text.
    - ``type == "finish"``: signals stream completion with ``finish_reason``
      and optional ``model_version`` / token usage counts when reported.
    """

    type: StreamEventType
    delta: str = ""
    finish_reason: str | None = None
    model_version: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatProviderError(RuntimeError):
    """Structured error raised by a chat provider during streaming."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@runtime_checkable
class ChatProvider(Protocol):
    """Protocol implemented by all chat model adapters (architecture §4)."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the configured chat model."""
        ...

    @property
    def version(self) -> str | None:
        """Server-reported model version or fingerprint, if exposed."""
        ...

    def stream(
        self,
        messages: Sequence[ChatMessage],
        params: ChatParams | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream assistant tokens followed by a final ``finish`` event."""
        ...

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count in the chat tokenizer (fallback: §17 item 2)."""
        ...

    async def test_connection(self) -> ConnectionStatus:
        """Probe provider reachability and model availability without raising."""
        ...
