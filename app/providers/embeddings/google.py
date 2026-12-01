"""Native Google Gemini REST embedding provider.

Implements ``POST {base_url}/models/{model}:batchEmbedContents`` with
``x-goog-api-key`` header, query/passage prefixes + Gemini ``taskType``,
batched HTTP calls, strict dimension verification, L2 normalization, and
``GET /models`` filtered to embedding-capable models.
"""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from app.providers.chat.google import (
    clean_google_model_id,
    extract_google_error,
    list_google_models,
)
from app.providers.common import (
    ConnectionStatus,
    ModelListResult,
    estimate_tokens_fallback,
    normalize_base_url,
)
from app.providers.embeddings.base import (
    EmbeddingFingerprint,
    EmbeddingKind,
    EmbeddingProviderError,
    l2_normalize,
)

_DEFAULT_BATCH_SIZE = 8
_DEFAULT_TIMEOUT = 300.0
_TEST_TIMEOUT_CAP = 15.0


class GoogleGeminiEmbeddingProvider:
    """Native Google Gemini ``:batchEmbedContents`` HTTP adapter."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        api_key: str | None = None,
        *,
        dim: int = 0,
        prefix_query: str = "",
        prefix_passage: str = "",
        batch_size: int = _DEFAULT_BATCH_SIZE,
        timeout: float = _DEFAULT_TIMEOUT,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if dim < 0:
            raise ValueError("dim must be >= 0")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self._base_url = normalize_base_url(base_url)
        self._model_id = clean_google_model_id(model_id)
        self._api_key = api_key.strip() if api_key else None
        self._dim = dim
        self._prefix_query = prefix_query
        self._prefix_passage = prefix_passage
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

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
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

    async def _embed_batch(
        self,
        client: httpx.AsyncClient,
        batch: list[str],
        kind: EmbeddingKind,
    ) -> list[list[float]]:
        url = f"{self._base_url}/models/{self._model_id}:batchEmbedContents"
        task_type = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        payload = {
            "requests": [
                {
                    "model": f"models/{self._model_id}",
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                }
                for text in batch
            ]
        }

        try:
            response = await client.post(url, json=payload, headers=self._headers())
        except httpx.TimeoutException as exc:
            raise EmbeddingProviderError(
                "timeout", f"Gemini embedding request timed out: {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError(
                "connection_error", f"Gemini embedding request failed: {exc}"
            ) from exc

        if response.status_code >= 400:
            code, msg = extract_google_error(response.status_code, response.content)
            raise EmbeddingProviderError(code, msg, status_code=response.status_code)

        try:
            body = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError(
                "invalid_response", f"Invalid JSON from :batchEmbedContents: {exc}"
            ) from exc

        embeddings = body.get("embeddings") if isinstance(body, dict) else None
        if not isinstance(embeddings, list):
            raise EmbeddingProviderError(
                "invalid_response", "Missing 'embeddings' list in Gemini response"
            )
        if len(embeddings) != len(batch):
            raise EmbeddingProviderError(
                "invalid_response",
                f"Expected {len(batch)} embeddings, got {len(embeddings)}",
            )

        results: list[list[float]] = []
        for entry in embeddings:
            if not isinstance(entry, dict) or not isinstance(entry.get("values"), list):
                raise EmbeddingProviderError(
                    "invalid_response", "Gemini embedding entry missing 'values' list"
                )
            normalized = l2_normalize(entry["values"])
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
            results.append(normalized)
        return results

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
                results.extend(await self._embed_batch(client, batch, kind))
        return results

    async def embed(
        self,
        texts: Sequence[str],
        kind: EmbeddingKind = "passage",
    ) -> list[list[float]]:
        return await self._embed_with_timeout(texts, kind, timeout=self._timeout)

    async def list_models(self) -> ModelListResult:
        """List Gemini models supporting ``embedContent`` / ``batchEmbedContents``."""
        return await list_google_models(
            self._base_url,
            self._api_key,
            kind="embeddings",
            timeout=min(self._timeout, _TEST_TIMEOUT_CAP),
            transport=self._transport,
        )

    async def test_connection(self) -> ConnectionStatus:
        """Probe ``:batchEmbedContents`` with a short string and verify vector dim."""
        if not self._base_url:
            return ConnectionStatus(
                ok=False, error="not_configured", detail="base_url is required"
            )

        probe_timeout = min(self._timeout, _TEST_TIMEOUT_CAP)
        discovered_models: tuple[str, ...] = ()
        original_model_id = self._model_id

        if not self._model_id:
            listed = await self.list_models()
            if not listed.ok:
                return ConnectionStatus(
                    ok=False, error=listed.error, detail=listed.detail
                )
            ids = tuple(m.id for m in listed.models)
            if not ids:
                return ConnectionStatus(
                    ok=False, error="not_configured", detail="model_id is required"
                )
            discovered_models = ids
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
