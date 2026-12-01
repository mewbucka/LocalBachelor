"""Native Google Gemini REST/SSE chat provider.

Implements ``POST {base_url}/models/{model}:streamGenerateContent?alt=sse``
with ``x-goog-api-key`` header, ``systemInstruction`` hoisting, thinking/thought
part streaming (mapped to ``StreamEvent(type="reasoning")``), ``GET /models``
filtered to ``generateContent`` models, and lightweight connection probing.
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

_DEFAULT_TIMEOUT = 60.0
_TEST_TIMEOUT_CAP = 15.0


def clean_google_model_id(model_id: str) -> str:
    """Strip optional leading ``models/`` prefix from a Gemini model ID."""
    cleaned = model_id.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    return cleaned


def extract_google_error(status_code: int, body: bytes) -> tuple[str, str]:
    """Return ``(error_code, message)`` for a Google Gemini HTTP error response."""
    fallback = f"HTTP {status_code}"
    msg = fallback
    reason = ""
    if body:
        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
        except ValueError:
            text = body.decode("utf-8", errors="replace").strip()
            msg = text[:300] if text else fallback
        else:
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    if isinstance(err.get("message"), str) and err["message"]:
                        msg = err["message"]
                    details = err.get("details")
                    if isinstance(details, list):
                        for item in details:
                            if isinstance(item, dict) and isinstance(item.get("reason"), str):
                                reason = item["reason"]
                                break
                elif isinstance(err, str) and err:
                    msg = err

    lower_msg = msg.lower()
    if status_code in (401, 403) or reason == "API_KEY_INVALID" or "api key" in lower_msg:
        return "auth_error", msg
    if status_code == 429:
        return "rate_limited", msg
    if status_code == 404:
        return "model_not_found", msg
    return "http_error", msg


_GEMINI_25_THINKING_BUDGETS: dict[str, int] = {
    "off": 0,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
}

_GEMINI_NEXT_THINKING_LEVELS: dict[str, str] = {
    "off": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
}


def _supports_include_thoughts(model_id: str) -> bool:
    """True for Gemini models known to support ``thinkingConfig.includeThoughts``."""
    lower = model_id.lower()
    if any(skip in lower for skip in ("image", "tts", "audio", "embedding", "aqa")):
        return False
    return (
        "2.5" in lower
        or "gemini-3" in lower
        or "gemini-4" in lower
        or "deep-research" in lower
        or "thinking" in lower
    )


def _is_legacy_gemini_25(model_id: str) -> bool:
    return "2.5" in model_id.lower()


def _prepare_google_payload(
    messages: Sequence[ChatMessage],
    model_id: str,
    params: ChatParams | None,
    *,
    default_temperature: float | None = None,
    default_max_tokens: int | None = None,
) -> dict[str, object]:
    system_parts: list[str] = []
    contents: list[dict[str, object]] = []
    for msg in messages:
        if msg.role == "system":
            if msg.content:
                system_parts.append(msg.content)
            continue
        role = "model" if msg.role == "assistant" else "user"
        if contents and contents[-1]["role"] == role:
            parts = contents[-1]["parts"]
            assert isinstance(parts, list)
            parts.append({"text": msg.content})
        else:
            contents.append({"role": role, "parts": [{"text": msg.content}]})

    if not contents:
        contents.append({"role": "user", "parts": [{"text": ""}]})

    payload: dict[str, object] = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

    gen_config: dict[str, object] = {}
    effort = params.reasoning_effort if params is not None else None
    temperature = (
        params.temperature
        if params is not None and params.temperature is not None
        else default_temperature
    )
    max_tokens = (
        params.max_tokens
        if params is not None and params.max_tokens is not None
        else default_max_tokens
    )
    if temperature is not None:
        gen_config["temperature"] = temperature
    if max_tokens is not None:
        gen_config["maxOutputTokens"] = max_tokens
    if params is not None:
        if params.top_p is not None:
            gen_config["topP"] = params.top_p
        if params.stop:
            gen_config["stopSequences"] = list(params.stop)

    if effort and effort != "auto":
        if _is_legacy_gemini_25(model_id):
            budget = _GEMINI_25_THINKING_BUDGETS[effort]
            tc: dict[str, object] = {"thinkingBudget": budget}
            if effort != "off":
                tc["includeThoughts"] = True
            gen_config["thinkingConfig"] = tc
        else:
            level = _GEMINI_NEXT_THINKING_LEVELS[effort]
            tc = {"thinkingLevel": level}
            if effort != "off":
                tc["includeThoughts"] = True
            gen_config["thinkingConfig"] = tc
    elif _supports_include_thoughts(model_id):
        gen_config["thinkingConfig"] = {"includeThoughts": True}

    if gen_config:
        payload["generationConfig"] = gen_config
    return payload


def _map_finish_reason(raw: str) -> str:
    upper = raw.upper()
    if upper == "STOP":
        return "stop"
    if upper == "MAX_TOKENS":
        return "length"
    return raw.lower()


async def list_google_models(
    base_url: str,
    api_key: str | None,
    *,
    kind: str,
    timeout: float,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelListResult:
    """Query ``GET {base_url}/models`` and filter for chat or embedding capabilities."""
    if not base_url:
        return ModelListResult(ok=False, error="not_configured", detail="base_url is required")

    url = f"{base_url}/models"
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["x-goog-api-key"] = api_key

    items: list[ModelInfo] = []
    seen: set[str] = set()
    page_token: str | None = None

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            transport=transport,
        ) as client:
            for _ in range(5):
                params: dict[str, str] = {"pageSize": "1000"}
                if page_token:
                    params["pageToken"] = page_token
                response = await client.get(url, headers=headers, params=params)
                if response.status_code >= 400:
                    code, msg = extract_google_error(response.status_code, response.content)
                    return ModelListResult(ok=False, error=code, detail=msg)
                try:
                    payload = response.json()
                except ValueError as exc:
                    return ModelListResult(
                        ok=False,
                        error="invalid_response",
                        detail=f"Invalid JSON from /models: {exc}",
                    )
                if not isinstance(payload, dict):
                    return ModelListResult(
                        ok=False,
                        error="invalid_response",
                        detail="Unexpected /models payload",
                    )

                raw_models = payload.get("models")
                if isinstance(raw_models, list):
                    for entry in raw_models:
                        if not isinstance(entry, dict):
                            continue
                        methods = entry.get("supportedGenerationMethods")
                        if not isinstance(methods, list):
                            methods = []
                        if kind == "embeddings":
                            if (
                                "embedContent" not in methods
                                and "batchEmbedContents" not in methods
                            ):
                                continue
                        else:
                            if "generateContent" not in methods:
                                continue

                        raw_name = entry.get("name")
                        if not isinstance(raw_name, str) or not raw_name.strip():
                            continue
                        clean_id = clean_google_model_id(raw_name)
                        if not clean_id or clean_id in seen:
                            continue
                        seen.add(clean_id)

                        display = entry.get("displayName")
                        name = (
                            display.strip()
                            if isinstance(display, str) and display.strip()
                            else None
                        )
                        ctx_raw = entry.get("inputTokenLimit")
                        context_length = (
                            ctx_raw
                            if isinstance(ctx_raw, int)
                            and not isinstance(ctx_raw, bool)
                            and ctx_raw > 0
                            else None
                        )
                        items.append(
                            ModelInfo(id=clean_id, name=name, context_length=context_length)
                        )

                next_token = payload.get("nextPageToken")
                if isinstance(next_token, str) and next_token:
                    page_token = next_token
                else:
                    break
    except httpx.TimeoutException as exc:
        return ModelListResult(ok=False, error="timeout", detail=str(exc))
    except httpx.HTTPError as exc:
        return ModelListResult(ok=False, error="connection_error", detail=str(exc))

    return ModelListResult(ok=True, models=tuple(items))


class GoogleGeminiChatProvider:
    """Native Google Gemini REST/SSE chat adapter."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        *,
        default_temperature: float | None = None,
        default_max_tokens: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._base_url = normalize_base_url(base_url)
        self._model_id = clean_google_model_id(model_id)
        self._api_key = api_key.strip() if api_key else None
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
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key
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
        """Stream Gemini SSE chunks, mapping ``part.thought`` to ``reasoning`` events."""
        if not self._base_url:
            raise ChatProviderError("not_configured", "Chat provider base_url is required")
        if not self._model_id:
            raise ChatProviderError("not_configured", "Chat provider model_id is required")

        payload = _prepare_google_payload(
            messages,
            self._model_id,
            params,
            default_temperature=self._default_temperature,
            default_max_tokens=self._default_max_tokens,
        )
        url = f"{self._base_url}/models/{self._model_id}:streamGenerateContent"
        headers = self._headers(accept="text/event-stream")
        headers["Content-Type"] = "application/json"

        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        try:
            async with self._make_client(timeout=self._timeout) as client:
                async with client.stream(
                    "POST", url, params={"alt": "sse"}, json=payload, headers=headers
                ) as response:
                    if response.status_code >= 400:
                        body = await response.aread()
                        code, msg = extract_google_error(response.status_code, body)
                        raise ChatProviderError(code, msg, status_code=response.status_code)

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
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
                                f"Malformed Gemini SSE JSON chunk: {exc}",
                            ) from exc

                        if not isinstance(chunk, dict):
                            raise ChatProviderError(
                                "invalid_stream", "Gemini SSE chunk must be a JSON object"
                            )

                        if "error" in chunk and chunk["error"] is not None:
                            err = chunk["error"]
                            msg = (
                                err.get("message", str(err))
                                if isinstance(err, dict)
                                else str(err)
                            )
                            raise ChatProviderError("provider_error", msg)

                        reported_ver = chunk.get("modelVersion")
                        if isinstance(reported_ver, str) and reported_ver:
                            self._version = reported_ver

                        usage = chunk.get("usageMetadata")
                        if isinstance(usage, dict):
                            pt = usage.get("promptTokenCount")
                            ct = usage.get("candidatesTokenCount")
                            if isinstance(pt, int) and not isinstance(pt, bool):
                                prompt_tokens = pt
                            if isinstance(ct, int) and not isinstance(ct, bool):
                                completion_tokens = ct

                        candidates = chunk.get("candidates")
                        if isinstance(candidates, list) and candidates:
                            first = candidates[0]
                            if isinstance(first, dict):
                                raw_reason = first.get("finishReason")
                                if isinstance(raw_reason, str) and raw_reason:
                                    finish_reason = _map_finish_reason(raw_reason)
                                content = first.get("content")
                                parts = (
                                    content.get("parts") if isinstance(content, dict) else None
                                )
                                if isinstance(parts, list):
                                    for part in parts:
                                        if not isinstance(part, dict):
                                            continue
                                        text = part.get("text")
                                        if not isinstance(text, str) or not text:
                                            continue
                                        if part.get("thought") is True:
                                            yield StreamEvent(
                                                type="reasoning",
                                                delta=text,
                                                model_version=self._version,
                                            )
                                        else:
                                            yield StreamEvent(
                                                type="token",
                                                delta=text,
                                                model_version=self._version,
                                            )
        except ChatProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ChatProviderError("timeout", f"Gemini request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise ChatProviderError("connection_error", f"Gemini request failed: {exc}") from exc

        yield StreamEvent(
            type="finish",
            finish_reason=finish_reason or "stop",
            model_version=self._version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def list_models(self) -> ModelListResult:
        """List Gemini models supporting ``generateContent``."""
        return await list_google_models(
            self._base_url,
            self._api_key,
            kind="chat",
            timeout=min(self._timeout, _TEST_TIMEOUT_CAP),
            transport=self._transport,
        )

    async def test_connection(self) -> ConnectionStatus:
        """Perform a lightweight ``:generateContent`` ping to verify key and model."""
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="base_url is required"
            )
        if not self._model_id:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="model_id is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        url = f"{self._base_url}/models/{self._model_id}:generateContent"
        headers = self._headers(accept="application/json")
        headers["Content-Type"] = "application/json"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "ping"}]}],
            "generationConfig": {"maxOutputTokens": 1},
        }

        try:
            async with self._make_client(timeout=probe_timeout) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            return ConnectionStatus(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            return ConnectionStatus(ok=False, error="connection_error", detail=str(exc))

        if response.status_code >= 400:
            code, msg = extract_google_error(response.status_code, response.content)
            return ConnectionStatus(ok=False, error=code, detail=msg, model_id=self._model_id)

        try:
            data = response.json()
        except ValueError as exc:
            return ConnectionStatus(
                ok=False,
                error="invalid_response",
                detail=f"Invalid JSON from :generateContent: {exc}",
            )

        if isinstance(data, dict):
            ver = data.get("modelVersion")
            if isinstance(ver, str) and ver:
                self._version = ver

        return ConnectionStatus(
            ok=True,
            detail="ok",
            model_id=self._model_id,
            version=self._version,
        )
