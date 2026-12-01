"""Generic OpenAI-compatible chat provider (architecture §4; roadmap 2.3).

Covers local servers (e.g. ``llama-server``, vLLM, Ollama ``/v1``) and hosted
OpenAI-compatible endpoints. Streaming over SSE (``stream=True``) is mandatory;
API keys are optional so local servers work keyless.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence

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
    parse_openai_model_items,
)

_DEFAULT_TIMEOUT = 60.0
_TEST_TIMEOUT_CAP = 15.0


def _normalize_base_url(base_url: str) -> str:
    return normalize_base_url(base_url)


def _extract_error_message(body: bytes, fallback: str) -> str:
    """Pull a concise message from an OpenAI-style JSON error body if present."""
    if not body:
        return fallback
    try:
        parsed = json.loads(body.decode("utf-8", errors="replace"))
    except ValueError:
        text = body.decode("utf-8", errors="replace").strip()
        return text[:300] if text else fallback
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"]
        if isinstance(err, str) and err:
            return err
        if isinstance(parsed.get("detail"), str):
            return parsed["detail"]
    return fallback


class OpenAICompatibleChatProvider:
    """OpenAI-compatible ``/chat/completions`` SSE streaming adapter."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        *,
        provider_id: str = "openai_compatible",
        extra_headers: Mapping[str, str] | None = None,
        models_path: str = "/models",
        fallback_models: Sequence[ModelInfo] = (),
        verify_completion: bool = False,
        default_temperature: float | None = None,
        default_max_tokens: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = _normalize_base_url(base_url)
        self._model_id = model_id.strip()
        self._api_key = api_key.strip() if api_key else None
        self._provider_id = provider_id.strip() or "openai_compatible"
        self._extra_headers = dict(extra_headers) if extra_headers else {}
        self._models_path = models_path if models_path.startswith("/") else f"/{models_path}"
        self._fallback_models = tuple(fallback_models)
        self._verify_completion = verify_completion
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
        headers = {"Accept": accept}
        headers.update(self._extra_headers)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _make_client(self, *, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            transport=self._transport,
        )

    def estimate_tokens(self, text: str) -> int:
        """Conservative Cyrillic-safe char-based fallback (architecture §17 #2)."""
        return estimate_tokens_fallback(text)

    async def stream(
        self,
        messages: Sequence[ChatMessage],
        params: ChatParams | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Stream token deltas over SSE, ending with a ``finish`` event."""
        if not self._base_url:
            raise ChatProviderError("not_configured", "Chat provider base_url is required")
        if not self._model_id:
            raise ChatProviderError("not_configured", "Chat provider model_id is required")

        payload: dict[str, object] = {
            "model": self._model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
        }
        temperature = (
            params.temperature
            if params is not None and params.temperature is not None
            else self._default_temperature
        )
        max_tokens = (
            params.max_tokens
            if params is not None and params.max_tokens is not None
            else self._default_max_tokens
        )
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if params is not None:
            if params.top_p is not None:
                payload["top_p"] = params.top_p
            if params.stop:
                payload["stop"] = list(params.stop)
            effort = params.reasoning_effort
            if effort and effort != "auto":
                if self._provider_id == "openrouter":
                    if effort == "off":
                        payload["reasoning"] = {"enabled": False}
                    else:
                        payload["reasoning"] = {"effort": effort}
                elif self._provider_id == "openai_compatible":
                    if effort == "off":
                        payload["chat_template_kwargs"] = {"enable_thinking": False}
                    else:
                        payload["reasoning_effort"] = effort
                else:
                    payload["reasoning_effort"] = "none" if effort == "off" else effort

        url = f"{self._base_url}/chat/completions"
        headers = self._headers(accept="text/event-stream")
        headers["Content-Type"] = "application/json"

        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        predicted_per_second: float | None = None
        prompt_per_second: float | None = None

        try:
            async with self._make_client(timeout=self._timeout) as client:
                async with client.stream("POST", url, json=payload, headers=headers) as response:
                    if response.status_code in (401, 403):
                        body = await response.aread()
                        msg = _extract_error_message(body, f"HTTP {response.status_code}")
                        raise ChatProviderError(
                            "auth_error", msg, status_code=response.status_code
                        )
                    if response.status_code == 429:
                        body = await response.aread()
                        msg = _extract_error_message(body, "HTTP 429")
                        raise ChatProviderError(
                            "rate_limited", msg, status_code=response.status_code
                        )
                    if response.status_code >= 400:
                        body = await response.aread()
                        msg = _extract_error_message(body, f"HTTP {response.status_code}")
                        code = (
                            "model_not_found"
                            if response.status_code == 404 and "model" in msg.lower()
                            else "http_error"
                        )
                        raise ChatProviderError(
                            code, msg, status_code=response.status_code
                        )

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break

                        try:
                            chunk = json.loads(data_str)
                        except ValueError as exc:
                            raise ChatProviderError(
                                "invalid_stream",
                                f"Malformed SSE JSON chunk: {exc}",
                            ) from exc

                        if not isinstance(chunk, dict):
                            raise ChatProviderError(
                                "invalid_stream", "SSE chunk must be a JSON object"
                            )

                        if "error" in chunk and chunk["error"] is not None:
                            err = chunk["error"]
                            msg = (
                                err.get("message", str(err))
                                if isinstance(err, dict)
                                else str(err)
                            )
                            raise ChatProviderError("provider_error", msg)

                        fingerprint = chunk.get("system_fingerprint")
                        reported_model = chunk.get("model")
                        if isinstance(fingerprint, str) and fingerprint:
                            self._version = fingerprint
                        elif self._version is None and isinstance(reported_model, str):
                            if reported_model:
                                self._version = reported_model

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            pt = usage.get("prompt_tokens")
                            ct = usage.get("completion_tokens")
                            if isinstance(pt, int) and not isinstance(pt, bool):
                                prompt_tokens = pt
                            if isinstance(ct, int) and not isinstance(ct, bool):
                                completion_tokens = ct

                        timings = chunk.get("timings")
                        if isinstance(timings, dict):
                            pps = timings.get("predicted_per_second")
                            prompt_ps = timings.get("prompt_per_second")
                            if (
                                isinstance(pps, int | float)
                                and not isinstance(pps, bool)
                                and pps > 0
                            ):
                                predicted_per_second = float(pps)
                            if (
                                isinstance(prompt_ps, int | float)
                                and not isinstance(prompt_ps, bool)
                                and prompt_ps > 0
                            ):
                                prompt_per_second = float(prompt_ps)

                        choices = chunk.get("choices")
                        if isinstance(choices, list) and choices:
                            first = choices[0]
                            if isinstance(first, dict):
                                reason = first.get("finish_reason")
                                if isinstance(reason, str) and reason:
                                    finish_reason = reason
                                delta = first.get("delta")
                                if isinstance(delta, dict):
                                    reasoning = delta.get("reasoning_content")
                                    if not isinstance(reasoning, str) or not reasoning:
                                        reasoning = delta.get("reasoning")
                                    if isinstance(reasoning, str) and reasoning:
                                        yield StreamEvent(
                                            type="reasoning",
                                            delta=reasoning,
                                            model_version=self._version,
                                        )
                                    content = delta.get("content")
                                    if isinstance(content, str) and content:
                                        yield StreamEvent(
                                            type="token",
                                            delta=content,
                                            model_version=self._version,
                                        )
        except ChatProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ChatProviderError("timeout", f"Chat request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ChatProviderError(
                "connection_error", f"Chat request failed: {exc}"
            ) from exc

        yield StreamEvent(
            type="finish",
            finish_reason=finish_reason or "stop",
            model_version=self._version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            predicted_per_second=predicted_per_second,
            prompt_per_second=prompt_per_second,
        )

    async def list_models(self) -> ModelListResult:
        """Query ``GET {models_path}`` and return parsed model metadata without raising."""
        if not self._base_url:
            return ModelListResult(
                ok=False, error="not_configured", detail="base_url is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        models_url = f"{self._base_url}{self._models_path}"
        headers = self._headers(accept="application/json")

        try:
            async with self._make_client(timeout=probe_timeout) as client:
                response = await client.get(models_url, headers=headers)
        except httpx.TimeoutException as exc:
            return ModelListResult(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            return ModelListResult(ok=False, error="connection_error", detail=str(exc))

        if response.status_code in (401, 403):
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return ModelListResult(ok=False, error="auth_error", detail=msg)

        if response.status_code == 429:
            msg = _extract_error_message(response.content, "HTTP 429")
            return ModelListResult(ok=False, error="rate_limited", detail=msg)

        if response.status_code in (404, 405):
            if self._fallback_models:
                return ModelListResult(ok=True, models=self._fallback_models, is_fallback=True)
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return ModelListResult(ok=False, error="http_error", detail=msg)

        if response.status_code >= 400:
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return ModelListResult(ok=False, error="http_error", detail=msg)

        try:
            payload = response.json()
        except ValueError as exc:
            return ModelListResult(
                ok=False,
                error="invalid_response",
                detail=f"Invalid JSON from {self._models_path}: {exc}",
            )

        if not isinstance(payload, dict):
            return ModelListResult(
                ok=False,
                error="invalid_response",
                detail=f"Unexpected {self._models_path} payload",
            )

        items = parse_openai_model_items(payload)
        return ModelListResult(ok=True, models=items)

    async def test_connection(self) -> ConnectionStatus:
        """Probe provider reachability and model availability without raising.

        For hosted OpenAI-compatible providers (``verify_completion=True``) with a
        configured ``model_id``, performs a lightweight completion ping to verify
        credentials and model routing end-to-end. For generic/local endpoints,
        probes ``GET /models`` (falling back to a 1-token stream on 404/405).
        """
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="base_url is required"
            )

        if self._verify_completion and self._model_id:
            return await self._probe_via_stream()

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        models_url = f"{self._base_url}{self._models_path}"
        headers = self._headers(accept="application/json")

        try:
            async with self._make_client(timeout=probe_timeout) as client:
                response = await client.get(models_url, headers=headers)
        except httpx.TimeoutException as exc:
            return ConnectionStatus(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            return ConnectionStatus(ok=False, error="connection_error", detail=str(exc))

        if response.status_code in (401, 403):
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return ConnectionStatus(ok=False, error="auth_error", detail=msg)

        if response.status_code == 429:
            msg = _extract_error_message(response.content, "HTTP 429")
            return ConnectionStatus(ok=False, error="rate_limited", detail=msg)

        if response.status_code in (404, 405):
            if not self._model_id:
                return ConnectionStatus(
                    ok=False, error="not_configured", detail="model_id is required"
                )
            return await self._probe_via_stream()

        if response.status_code >= 400:
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return ConnectionStatus(ok=False, error="http_error", detail=msg)

        try:
            payload = response.json()
        except ValueError as exc:
            return ConnectionStatus(
                ok=False, error="invalid_response", detail=f"Invalid JSON from /models: {exc}"
            )

        if not isinstance(payload, dict):
            return ConnectionStatus(
                ok=False, error="invalid_response", detail="Unexpected /models payload"
            )

        items = parse_openai_model_items(payload)
        ids = [item.id for item in items]

        if not self._model_id:
            if ids:
                return ConnectionStatus(
                    ok=True,
                    detail="ok",
                    model_id=ids[0],
                    version=self._version,
                    models=tuple(ids),
                )
            return ConnectionStatus(
                ok=False,
                error="not_configured",
                detail="model_id is required",
                models=(),
            )

        if ids and self._model_id not in ids:
            preview = ", ".join(ids[:5])
            return ConnectionStatus(
                ok=False,
                error="model_not_found",
                detail=f"Model '{self._model_id}' not in /models ({preview})",
                model_id=self._model_id,
                models=tuple(ids),
            )

        return ConnectionStatus(
            ok=True,
            detail="ok",
            model_id=self._model_id,
            version=self._version,
            models=tuple(ids),
        )

    async def _probe_via_stream(self) -> ConnectionStatus:
        """Lightweight completion ping via SSE stream."""
        try:
            async for _event in self.stream(
                [ChatMessage(role="user", content="ping")],
                ChatParams(max_tokens=16, temperature=0.0),
            ):
                pass
        except ChatProviderError as exc:
            return ConnectionStatus(ok=False, error=exc.code, detail=exc.message)
        return ConnectionStatus(
            ok=True,
            detail="ok",
            model_id=self._model_id,
            version=self._version,
        )
