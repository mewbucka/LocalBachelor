"""Chat provider protocol and adapters (architecture §4; roadmap 2.3)."""

from __future__ import annotations

from app.providers.chat.base import (
    ChatMessage,
    ChatParams,
    ChatProvider,
    ChatProviderError,
    StreamEvent,
)
from app.providers.chat.openai_compatible import OpenAICompatibleChatProvider

__all__ = [
    "ChatMessage",
    "ChatParams",
    "ChatProvider",
    "ChatProviderError",
    "OpenAICompatibleChatProvider",
    "StreamEvent",
]
