"""In-memory detached background chat run manager.

Decouples LLM streaming, citation validation, and SQLite persistence from the
lifetime of any individual HTTP/SSE connection so closing a tab, reloading, or
switching conversations never aborts generation or loses tokens.

Scoped strictly by ``(owner_id, conversation_id)``:
- At most one active run per ``conversation_id`` (duplicate sends raise
  :class:`RunAlreadyActiveError` -> HTTP 409 Conflict).
- Parallel runs across different conversations or projects are permitted.
- Disconnecting an SSE subscriber only closes that subscriber's queue; the
  background ``asyncio.Task`` runs to completion and persists the assistant
  message, validated citations, provenance, and telemetry to SQLite.
- Explicit stop cancels the ``asyncio.Task`` (closing the upstream HTTP stream
  immediately so local ``llama-server`` stops) and allows the runner to persist
  non-empty partial output cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.services.chat import format_sse_event

logger = logging.getLogger(__name__)


class RunAlreadyActiveError(RuntimeError):
    """Raised when a conversation already has an active background generation run."""


@dataclass(frozen=True)
class BufferedEvent:
    """One SSE frame buffered in memory for live tailing and reconnect replay."""

    event: str
    data: dict[str, Any]
    frame: str


class ActiveChatRun:
    """State and fan-out buffer for a single in-flight background chat turn."""

    def __init__(
        self,
        *,
        owner_id: int,
        project_id: int,
        conversation_id: int,
        mode: str,
        user_message_id: int | None = None,
    ) -> None:
        self.owner_id = owner_id
        self.project_id = project_id
        self.conversation_id = conversation_id
        self.mode = mode
        self.user_message_id = user_message_id
        self.persisted_message_id: int | None = None
        self.started_at = time.monotonic()
        self.events: list[BufferedEvent] = []
        self.done: bool = False
        self.cancelled: bool = False
        self.task: asyncio.Task[None] | None = None
        self._subscribers: set[asyncio.Queue[BufferedEvent | None]] = set()

    def publish(self, event: str, data: Mapping[str, Any]) -> None:
        """Buffer an SSE event and deliver it to all active subscribers."""
        payload = dict(data)
        item = BufferedEvent(
            event=event,
            data=payload,
            frame=format_sse_event(event, payload),
        )
        self.events.append(item)
        for queue in list(self._subscribers):
            queue.put_nowait(item)

    def finish(self) -> None:
        """Mark the run finished and notify all subscribers to close."""
        if self.done:
            return
        self.done = True
        for queue in list(self._subscribers):
            queue.put_nowait(None)

    async def subscribe(self) -> AsyncIterator[str]:
        """Replay buffered events immediately, then tail live SSE frames until finish."""
        snapshot = list(self.events)
        queue: asyncio.Queue[BufferedEvent | None] | None = None
        if not self.done:
            queue = asyncio.Queue()
            self._subscribers.add(queue)
        try:
            for item in snapshot:
                yield item.frame
            if queue is None:
                return
            while True:
                next_item = await queue.get()
                if next_item is None:
                    break
                yield next_item.frame
        finally:
            if queue is not None:
                self._subscribers.discard(queue)


RunCoroutineFactory = Callable[[ActiveChatRun], Awaitable[None]]


class ActiveRunManager:
    """Owner- and conversation-scoped registry of in-flight background chat runs."""

    def __init__(self) -> None:
        self._runs: dict[tuple[int, int], ActiveChatRun] = {}

    def get_active(self, owner_id: int, conversation_id: int) -> ActiveChatRun | None:
        """Return the active run for ``(owner_id, conversation_id)``, or ``None``."""
        run = self._runs.get((owner_id, conversation_id))
        if run is None or run.done:
            return None
        return run

    def has_active(self, owner_id: int, conversation_id: int) -> bool:
        """True if ``(owner_id, conversation_id)`` currently has an active run."""
        return self.get_active(owner_id, conversation_id) is not None

    def active_conversation_ids(self, owner_id: int) -> list[int]:
        """Return sorted conversation IDs currently generating for ``owner_id``."""
        return sorted(
            conv_id
            for (uid, conv_id), run in self._runs.items()
            if uid == owner_id and not run.done
        )

    def start_run(
        self,
        *,
        owner_id: int,
        project_id: int,
        conversation_id: int,
        mode: str,
        user_message_id: int | None,
        runner: RunCoroutineFactory,
    ) -> ActiveChatRun:
        """Register and spawn a detached background ``asyncio.Task`` for a chat turn."""
        key = (owner_id, conversation_id)
        existing = self._runs.get(key)
        if existing is not None and not existing.done:
            raise RunAlreadyActiveError(
                f"Conversation {conversation_id} already has an active run"
            )

        run = ActiveChatRun(
            owner_id=owner_id,
            project_id=project_id,
            conversation_id=conversation_id,
            mode=mode,
            user_message_id=user_message_id,
        )
        self._runs[key] = run

        async def _lifecycle() -> None:
            try:
                await runner(run)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "unhandled error in detached chat run",
                    extra={"owner_id": owner_id, "conversation_id": conversation_id},
                )
            finally:
                run.finish()
                if self._runs.get(key) is run:
                    self._runs.pop(key, None)

        run.task = asyncio.create_task(
            _lifecycle(),
            name=f"lb-chat-run-{owner_id}-{conversation_id}",
        )
        return run

    async def stop_run(
        self,
        owner_id: int,
        conversation_id: int,
        *,
        timeout: float = 5.0,
    ) -> tuple[bool, int | None]:
        """Cancel the active run for ``(owner_id, conversation_id)`` and await cleanup.

        Returns ``(was_active, persisted_message_id)``.
        """
        run = self.get_active(owner_id, conversation_id)
        if run is None:
            return False, None

        run.cancelled = True
        task = run.task
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except (asyncio.CancelledError, TimeoutError):
                pass
            except Exception:
                logger.debug(
                    "stopped chat run raised during cancellation",
                    extra={"owner_id": owner_id, "conversation_id": conversation_id},
                    exc_info=True,
                )
        return True, run.persisted_message_id

    async def shutdown(self, *, timeout: float = 5.0) -> None:
        """Cancel all active background chat runs cleanly on FastAPI lifespan exit."""
        active = [run for run in list(self._runs.values()) if not run.done]
        tasks: list[asyncio.Task[None]] = []
        for run in active:
            run.cancelled = True
            if run.task is not None and not run.task.done():
                run.task.cancel()
                tasks.append(run.task)
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=timeout,
                )
            except TimeoutError:
                logger.warning("timed out waiting for %d chat runs to cancel", len(tasks))
        for run in active:
            run.finish()
        self._runs.clear()
