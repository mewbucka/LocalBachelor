"""OpenAI-compatible HTTP embedding provider (architecture §4, §5; roadmap 2.4).

Covers local GGUF embedding models served via ``llama-server --embedding`` as
well as any OpenAI-compatible ``/v1/embeddings`` endpoint. Enforces query and
passage prefixes, batched HTTP calls, strict dimension verification, and L2
normalization on every returned vector.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import httpx

from app.providers.common import (
    ConnectionStatus,
    ModelInfo,
    ModelListResult,
    estimate_tokens_fallback,
    normalize_base_url,
    parse_openai_model_items,
)
from app.providers.embeddings.base import (
    EmbeddingFingerprint,
    EmbeddingKind,
    EmbeddingProviderError,
    l2_normalize,
)

_DEFAULT_BATCH_SIZE = 32
_DEFAULT_TIMEOUT = 60.0
_TEST_TIMEOUT_CAP = 15.0


def _normalize_base_url(base_url: str) -> str:
    return normalize_base_url(base_url)


def _extract_error_message(body: bytes, fallback: str) -> str:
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


class OpenAICompatibleEmbeddingProvider:
    """OpenAI-compatible ``/embeddings`` HTTP adapter (keyless or Bearer auth)."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        *,
        dim: int = 0,
        prefix_query: str = "",
        prefix_passage: str = "",
        extra_headers: Mapping[str, str] | None = None,
        models_path: str = "/models",
        fallback_models: Sequence[ModelInfo] = (),
        filter_embedding_models: bool = False,
        batch_size: int = _DEFAULT_BATCH_SIZE,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if dim < 0:
            raise ValueError("dim must be >= 0")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._base_url = _normalize_base_url(base_url)
        self._model_id = model_id.strip()
        self._api_key = api_key.strip() if api_key else None
        self._dim = dim
        self._prefix_query = prefix_query
        self._prefix_passage = prefix_passage
        self._extra_headers = dict(extra_headers) if extra_headers else {}
        self._models_path = models_path if models_path.startswith("/") else f"/{models_path}"
        self._fallback_models = tuple(fallback_models)
        self._filter_embedding_models = filter_embedding_models
        self._batch_size = batch_size
        self._timeout = timeout
        self._transport = transport

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def normalize(self) -> str:
        return "l2"

    @property
    def prefix_query(self) -> str:
        return self._prefix_query

    @property
    def prefix_passage(self) -> str:
        return self._prefix_passage

    @property
    def fingerprint(self) -> EmbeddingFingerprint:
        return EmbeddingFingerprint(
            model_id=self._model_id,
            dim=self._dim,
            normalize=self.normalize,
            prefix_query=self._prefix_query,
            prefix_passage=self._prefix_passage,
        )

    def _headers(self, *, include_content_type: bool = True) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if include_content_type:
            headers["Content-Type"] = "application/json"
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

    async def _embed_batch(
        self,
        client: httpx.AsyncClient,
        batch: list[str],
    ) -> list[list[float]]:
        url = f"{self._base_url}/embeddings"
        payload: dict[str, object] = {
            "model": self._model_id,
            "input": batch,
        }
        try:
            response = await client.post(url, json=payload, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise EmbeddingProviderError(
                "timeout", f"Embedding request timed out: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError(
                "connection_error", f"Embedding request failed: {exc}"
            ) from exc

        if response.status_code in (401, 403):
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            raise EmbeddingProviderError(
                "auth_error", msg, status_code=response.status_code
            )
        if response.status_code == 429:
            msg = _extract_error_message(response.content, "HTTP 429")
            raise EmbeddingProviderError(
                "rate_limited", msg, status_code=response.status_code
            )
        if response.status_code >= 400:
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            code = (
                "model_not_found"
                if response.status_code == 404 and "model" in msg.lower()
                else "http_error"
            )
            raise EmbeddingProviderError(
                code, msg, status_code=response.status_code
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError(
                "invalid_response", f"Invalid JSON from /embeddings: {exc}"
            ) from exc

        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise EmbeddingProviderError(
                "invalid_response", "Missing 'data' list in /embeddings response"
            )

        items = body["data"]
        if len(items) != len(batch):
            raise EmbeddingProviderError(
                "invalid_response",
                f"Expected {len(batch)} embeddings, got {len(items)}",
            )

        # Preserve input ordering even if a server returns out-of-order indices.
        ordered: list[list[float] | None] = [None] * len(batch)
        for fallback_idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise EmbeddingProviderError(
                    "invalid_response", "Embedding entry must be a JSON object"
                )
            idx_raw = item.get("index", fallback_idx)
            if isinstance(idx_raw, bool) or not isinstance(idx_raw, int):
                raise EmbeddingProviderError(
                    "invalid_response", "Embedding entry 'index' must be an integer"
                )
            if not 0 <= idx_raw < len(batch) or ordered[idx_raw] is not None:
                raise EmbeddingProviderError(
                    "invalid_response", f"Invalid or duplicate embedding index {idx_raw}"
                )
            raw_vec = item.get("embedding")
            if not isinstance(raw_vec, list):
                raise EmbeddingProviderError(
                    "invalid_response", "Embedding entry missing 'embedding' list"
                )
            normalized = l2_normalize(raw_vec)
            actual_dim = len(normalized)
            if self._dim > 0 and actual_dim != self._dim:
                raise EmbeddingProviderError(
                    "dim_mismatch",
                    f"Expected embedding dim {self._dim}, got {actual_dim}",
                    expected_dim=self._dim,
                    actual_dim=actual_dim,
                )
            if self._dim == 0:
                self._dim = actual_dim
            ordered[idx_raw] = normalized

        return [vec for vec in ordered if vec is not None]

    async def _embed_with_timeout(
        self,
        texts: Sequence[str],
        kind: EmbeddingKind,
        *,
        timeout: float,
    ) -> list[list[float]]:
        if kind not in ("query", "passage"):
            raise ValueError(f"Unsupported embedding kind: {kind!r}")
        if not texts:
            return []
        if not self._base_url:
            raise EmbeddingProviderError(
                "not_configured", "Embedding provider base_url is required"
            )
        if not self._model_id:
            raise EmbeddingProviderError(
                "not_configured", "Embedding provider model_id is required"
            )

        prefix = self._prefix_query if kind == "query" else self._prefix_passage
        prefixed = [f"{prefix}{text}" for text in texts]

        results: list[list[float]] = []
        async with self._make_client(timeout=timeout) as client:
            for start in range(0, len(prefixed), self._batch_size):
                batch = prefixed[start : start + self._batch_size]
                results.extend(await self._embed_batch(client, batch))
        return results

    async def embed(
        self,
        texts: Sequence[str],
        kind: EmbeddingKind = "passage",
    ) -> list[list[float]]:
        """Embed ``texts`` in batches with ``kind`` prefix and L2 normalization."""
        return await self._embed_with_timeout(texts, kind, timeout=self._timeout)

    async def list_models(self) -> ModelListResult:
        """Query ``GET {models_path}`` and return parsed model metadata without raising."""
        if not self._base_url:
            return ModelListResult(
                ok=False, error="not_configured", detail="base_url is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        models_url = f"{self._base_url}{self._models_path}"
        headers = self._headers(include_content_type=False)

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

        items = parse_openai_model_items(
            payload, filter_embeddings=self._filter_embedding_models
        )
        return ModelListResult(ok=True, models=items)

    async def _discover_models(
        self, *, timeout: float
    ) -> tuple[list[str], ConnectionStatus | None]:
        """Query ``GET {models_path}`` to discover served model IDs."""
        models_url = f"{self._base_url}{self._models_path}"
        headers = self._headers(include_content_type=False)

        try:
            async with self._make_client(timeout=timeout) as client:
                response = await client.get(models_url, headers=headers)
        except httpx.TimeoutException as exc:
            return [], ConnectionStatus(ok=False, error="timeout", detail=str(exc))
        except httpx.HTTPError as exc:
            return [], ConnectionStatus(ok=False, error="connection_error", detail=str(exc))

        if response.status_code in (401, 403):
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return [], ConnectionStatus(ok=False, error="auth_error", detail=msg)

        if response.status_code == 429:
            msg = _extract_error_message(response.content, "HTTP 429")
            return [], ConnectionStatus(ok=False, error="rate_limited", detail=msg)

        if response.status_code in (404, 405):
            return [], None

        if response.status_code >= 400:
            msg = _extract_error_message(response.content, f"HTTP {response.status_code}")
            return [], ConnectionStatus(ok=False, error="http_error", detail=msg)

        try:
            payload = response.json()
        except ValueError as exc:
            return [], ConnectionStatus(
                ok=False, error="invalid_response", detail=f"Invalid JSON from /models: {exc}"
            )

        if not isinstance(payload, dict):
            return [], ConnectionStatus(
                ok=False, error="invalid_response", detail="Unexpected /models payload"
            )

        items = parse_openai_model_items(
            payload, filter_embeddings=self._filter_embedding_models
        )
        return [item.id for item in items], None

    async def test_connection(self) -> ConnectionStatus:
        """Probe ``POST /embeddings`` and verify the returned vector dimension.

        When ``model_id`` is empty, queries ``GET /models`` first and, if the
        server advertises models, probes ``POST /embeddings`` with the first
        discovered model ID and returns all discovered IDs.
        """
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="base_url is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        discovered_models: tuple[str, ...] = ()
        original_model_id = self._model_id
        if not self._model_id:
            ids, err_status = await self._discover_models(timeout=probe_timeout)
            if err_status is not None:
                return err_status
            if not ids:
                return ConnectionStatus(
                    ok=False, error="not_configured", detail="model_id is required"
                )
            discovered_models = tuple(ids)
            self._model_id = ids[0]

        try:
            vectors = await self._embed_with_timeout(
                ["connection test"],
                kind="query",
                timeout=probe_timeout,
            )
        except EmbeddingProviderError as exc:
            probed_model = self._model_id
            if not original_model_id:
                self._model_id = original_model_id
            return ConnectionStatus(
                ok=False,
                error=exc.code,
                detail=exc.message,
                model_id=probed_model,
                dim=exc.actual_dim,
                models=discovered_models,
            )

        probed_model = self._model_id
        if not original_model_id:
            self._model_id = original_model_id
        actual_dim = len(vectors[0])
        return ConnectionStatus(
            ok=True,
            detail=f"ok (dim={actual_dim})",
            model_id=probed_model,
            dim=actual_dim,
            models=discovered_models,
        )
