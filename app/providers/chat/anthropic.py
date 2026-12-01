"""Native Anthropic Messages API chat provider.

Implements ``POST {base_url}/messages`` with ``x-api-key`` and
``anthropic-version: 2023-06-01`` headers, top-level ``system`` message
hoisting, SSE streaming for ``text_delta`` and ``thinking_delta`` blocks,
model listing via ``GET {base_url}/models`` (with curated fallback models),
and lightweight connection probing.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence

import httpx

from app.providers.chat.base import (
    ChatMessage,
    ChatParams,
    ChatProviderError,
    StreamEvent,
)
from app.providers.common import (
    ConnectionStatus,
    ModelInfo,
    ModelListResult,
    estimate_tokens_fallback,
    normalize_base_url,
)
from app.providers.registry import ANTHROPIC_FALLBACK_MODELS

ANTHROPIC_VERSION = "2023-06-01"
_DEFAULT_MAX_TOKENS = 4096
_DEFAULT_TIMEOUT = 60.0
_TEST_TIMEOUT_CAP = 15.0


_ANTHROPIC_THINKING_BUDGETS: dict[str, int] = {
    "low": 2048,
    "medium": 8192,
    "high": 24576,
}


def _extract_error(body: bytes, fallback: str) -> tuple[str | None, str]:
    """Return ``(error_type, message)`` from an Anthropic JSON error body."""
    if not body:
        return None, fallback
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        text = body.decode("utf-8", errors="replace").strip()
        return None, text[:300] if text else fallback
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            raw_type = err.get("type")
            raw_msg = err.get("message")
            err_type = raw_type if isinstance(raw_type, str) else None
            msg = raw_msg if isinstance(raw_msg, str) and raw_msg else fallback
            return err_type, msg
        if isinstance(err, str) and err:
            return None, err
        if isinstance(parsed.get("message"), str):
            return None, parsed["message"]
    return None, fallback


def _prepare_messages(
    messages: Sequence[ChatMessage],
) -> tuple[str | None, list[dict[str, str]]]:
    """Hoist ``system`` messages to top-level string and merge adjacent same-role turns."""
    system_parts: list[str] = []
    conversation: list[dict[str, str]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        role = "assistant" if msg.role == "assistant" else "user"
        if conversation and conversation[-1]["role"] == role:
            conversation[-1]["content"] = f"{conversation[-1]['content']}\n\n{msg.content}"
        else:
            conversation.append({"role": role, "content": msg.content})

    if not conversation:
        conversation.append({"role": "user", "content": ""})

    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, conversation


class AnthropicChatProvider:
    """Native Anthropic ``/messages`` SSE streaming adapter."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        *,
        fallback_models: Sequence[ModelInfo] = ANTHROPIC_FALLBACK_MODELS,
        default_temperature: float | None = None,
        default_max_tokens: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = normalize_base_url(base_url)
        self._model_id = model_id.strip()
        self._api_key = api_key.strip() if api_key else None
        self._fallback_models = tuple(fallback_models)
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._timeout = timeout
        self._transport = transport
        self._version: str | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def version(self) -> str | None:
        return self._version

    def _headers(self, *, accept: str) -> dict[str, str]:
        headers = {
            "Accept": accept,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key
        return headers

    def _make_client(self, *, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            transport=self._transport,
        )

    def estimate_tokens(self, text: str) -> int:
        return estimate_tokens_fallback(text)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        params: ChatParams | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream Anthropic SSE events (text_delta -> token, thinking_delta -> reasoning)."""
        if not self._base_url:
            raise ChatProviderError("not_configured", "Chat provider base_url is required")
        if not self._model_id:
            raise ChatProviderError("not_configured", "Chat provider model_id is required")

        system_text, conv_messages = _prepare_messages(messages)
        effort = params.reasoning_effort if params is not None else None
        thinking_budget = _ANTHROPIC_THINKING_BUDGETS.get(effort or "")
        max_tokens = (
            params.max_tokens
            if params is not None and params.max_tokens is not None
            else (
                self._default_max_tokens
                if self._default_max_tokens is not None
                else _DEFAULT_MAX_TOKENS
            )
        )
        if thinking_budget is not None and max_tokens <= thinking_budget:
            max_tokens = thinking_budget + _DEFAULT_MAX_TOKENS
        payload: dict[str, object] = {
            "model": self._model_id,
            "max_tokens": max_tokens,
            "messages": conv_messages,
            "stream": True,
        }
        if system_text:
            payload["system"] = system_text
        if thinking_budget is not None:
            payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
        temperature = (
            params.temperature
            if params is not None and params.temperature is not None
            else self._default_temperature
        )
        if temperature is not None and thinking_budget is None:
            payload["temperature"] = temperature
        if params is not None:
            if params.top_p is not None:
                payload["top_p"] = params.top_p
            if params.stop:
                payload["stop_sequences"] = list(params.stop)

        url = f"{self._base_url}/messages"
        headers = self._headers(accept="text/event-stream")
        headers["Content-Type"] = "application/json"

        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        try:
            async with self._make_client(timeout=self._timeout) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code in (401, 403):
                        body = await response.aread()
                        _, msg = _extract_error(body, f"HTTP {response.status_code}")
                        raise ChatProviderError(
                            "auth_error", msg, status_code=response.status_code
                        )
                    if response.status_code == 429:
                        body = await response.aread()
                        _, msg = _extract_error(body, "HTTP 429")
                        raise ChatProviderError(
                            "rate_limited", msg, status_code=response.status_code
                        )
                    if response.status_code >= 400:
                        body = await response.aread()
                        err_type, msg = _extract_error(body, f"HTTP {response.status_code}")
                        code = (
                            "model_not_found"
                            if response.status_code == 404 or err_type == "not_found_error"
                            else "http_error"
                        )
                        raise ChatProviderError(
                            code, msg, status_code=response.status_code
                        )

                    current_event: str | None = None
                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line:
                            current_event = None
                            continue
                        if line.startswith(":"):
                            continue
                        if line.startswith("event:"):
                            current_event = line[6:].strip()
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue

                        try:
                            chunk = json.loads(data_str)
                        except ValueError as exc:
                            raise ChatProviderError(
                                "invalid_stream",
                                f"Malformed Anthropic SSE JSON chunk: {exc}",
                            ) from exc

                        if not isinstance(chunk, dict):
                            raise ChatProviderError(
                                "invalid_stream", "Anthropic SSE chunk must be a JSON object"
                            )

                        event_type = chunk.get("type")
                        if not isinstance(event_type, str) or not event_type:
                            event_type = current_event or ""

                        if event_type == "error":
                            err = chunk.get("error")
                            msg = (
                                err.get("message", str(err))
                                if isinstance(err, dict)
                                else str(err or "Anthropic stream error")
                            )
                            raise ChatProviderError("provider_error", msg)

                        if event_type == "message_start":
                            message = chunk.get("message")
                            if isinstance(message, dict):
                                reported_model = message.get("model")
                                if isinstance(reported_model, str) and reported_model:
                                    self._version = reported_model
                                usage = message.get("usage")
                                if isinstance(usage, dict):
                                    in_tok = usage.get("input_tokens")
                                    if isinstance(in_tok, int) and not isinstance(in_tok, bool):
                                        prompt_tokens = in_tok

                        elif event_type == "content_block_delta":
                            delta = chunk.get("delta")
                            if isinstance(delta, dict):
                                delta_type = delta.get("type")
                                if delta_type == "thinking_delta":
                                    thinking = delta.get("thinking")
                                    if isinstance(thinking, str) and thinking:
                                        yield StreamEvent(
                                            type="reasoning",
                                            delta=thinking,
                                            model_version=self._version,
                                        )
                                elif delta_type == "text_delta":
                                    text = delta.get("text")
                                    if isinstance(text, str) and text:
                                        yield StreamEvent(
                                            type="token",
                                            delta=text,
                                            model_version=self._version,
                                        )

                        elif event_type == "message_delta":
                            delta = chunk.get("delta")
                            if isinstance(delta, dict):
                                reason = delta.get("stop_reason")
                                if isinstance(reason, str) and reason:
                                    finish_reason = (
                                        "stop" if reason == "end_turn" else reason
                                    )
                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                out_tok = usage.get("output_tokens")
                                if isinstance(out_tok, int) and not isinstance(out_tok, bool):
                                    completion_tokens = out_tok

                        elif event_type == "message_stop":
                            break
        except ChatProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ChatProviderError("timeout", f"Anthropic request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ChatProviderError(
                "connection_error", f"Anthropic request failed: {exc}"
            ) from exc

        yield StreamEvent(
            type="finish",
            finish_reason=finish_reason or "stop",
            model_version=self._version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def list_models(self) -> ModelListResult:
        """Query ``GET {base_url}/models`` with curated Claude fallback if unavailable."""
        if not self._base_url:
            if self._fallback_models:
                return ModelListResult(ok=True, models=self._fallback_models, is_fallback=True)
            return ModelListResult(
                ok=False, error="not_configured", detail="base_url is required"
            )

        if not self._api_key and self._fallback_models:
            return ModelListResult(ok=True, models=self._fallback_models, is_fallback=True)

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        url = f"{self._base_url}/models"
        headers = self._headers(accept="application/json")

        try:
            async with self._make_client(timeout=probe_timeout) as client:
                response = await client.get(url, headers=headers)
        except httpx.TimeoutException as exc:
            if self._fallback_models:
                return ModelListResult(
                    ok=True, models=self._fallback_models, detail=str(exc), is_fallback=True
                )
            return ModelListResult(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            if self._fallback_models:
                return ModelListResult(
                    ok=True, models=self._fallback_models, detail=str(exc), is_fallback=True
                )
            return ModelListResult(ok=False, error="connection_error", detail=str(exc))

        if response.status_code >= 400:
            _, msg = _extract_error(response.content, f"HTTP {response.status_code}")
            if self._fallback_models:
                return ModelListResult(
                    ok=True, models=self._fallback_models, detail=msg, is_fallback=True
                )
            err_code = (
                "auth_error"
                if response.status_code in (401, 403)
                else ("rate_limited" if response.status_code == 429 else "http_error")
            )
            return ModelListResult(ok=False, error=err_code, detail=msg)

        try:
            payload = response.json()
        except ValueError as exc:
            if self._fallback_models:
                return ModelListResult(
                    ok=True, models=self._fallback_models, detail=str(exc), is_fallback=True
                )
            return ModelListResult(
                ok=False, error="invalid_response", detail=f"Invalid JSON from /models: {exc}"
            )

        data = payload.get("data") if isinstance(payload, dict) else None
        items: list[ModelInfo] = []
        if isinstance(data, list):
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                raw_id = entry.get("id")
                if not isinstance(raw_id, str) or not raw_id.strip():
                    continue
                display_name = entry.get("display_name")
                name = (
                    display_name.strip()
                    if isinstance(display_name, str) and display_name.strip()
                    else None
                )
                items.append(ModelInfo(id=raw_id.strip(), name=name))

        if not items and self._fallback_models:
            return ModelListResult(ok=True, models=self._fallback_models, is_fallback=True)
        return ModelListResult(ok=True, models=tuple(items))

    async def test_connection(self) -> ConnectionStatus:
        """Perform a lightweight real ``POST /messages`` ping to verify key and model."""
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="base_url is required"
            )
        if not self._model_id:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="model_id is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        url = f"{self._base_url}/messages"
        headers = self._headers(accept="application/json")
        headers["Content-Type"] = "application/json"
        payload = {
            "model": self._model_id,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
        }

        try:
            async with self._make_client(timeout=probe_timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            return ConnectionStatus(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            return ConnectionStatus(ok=False, error="connection_error", detail=str(exc))

        if response.status_code in (401, 403):
            _, msg = _extract_error(response.content, f"HTTP {response.status_code}")
            return ConnectionStatus(ok=False, error="auth_error", detail=msg)
        if response.status_code == 429:
            _, msg = _extract_error(response.content, "HTTP 429")
            return ConnectionStatus(ok=False, error="rate_limited", detail=msg)
        if response.status_code >= 400:
            err_type, msg = _extract_error(response.content, f"HTTP {response.status_code}")
            code = (
                "model_not_found"
                if response.status_code == 404 or err_type == "not_found_error"
                else "http_error"
            )
            return ConnectionStatus(ok=False, error=code, detail=msg, model_id=self._model_id)

        try:
            data = response.json()
        except ValueError as exc:
            return ConnectionStatus(
                ok=False, error="invalid_response", detail=f"Invalid JSON from /messages: {exc}"
            )

        reported_model = data.get("model") if isinstance(data, dict) else None
        if isinstance(reported_model, str) and reported_model:
            self._version = reported_model

        return ConnectionStatus(
            ok=True,
            detail="ok",
            model_id=self._model_id,
            version=self._version,
        )
