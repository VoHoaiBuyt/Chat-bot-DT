"""Lightweight httpx-based remote embedding providers and factory."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings

from app.config import Settings

logger = logging.getLogger(__name__)


class _E5PrefixEmbeddings(Embeddings):
    """Adds E5 'passage: ' / 'query: ' prefixes when using multilingual-e5 models."""

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [
            text if text.startswith("passage: ") else f"passage: {text}"
            for text in texts
        ]
        return self._inner.embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        prefixed = text if text.startswith("query: ") else f"query: {text}"
        return self._inner.embed_query(prefixed)


class GeminiEmbeddings(Embeddings):
    """Google Gemini Embeddings client using httpx and x-goog-api-key header."""

    DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    MAX_BATCH_SIZE = 100

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        base_url: str = "",
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        raw_model = (model or "gemini-embedding-001").strip()
        self.model = raw_model[len("models/") :] if raw_model.startswith("models/") else raw_model
        self.base_url = (base_url.strip() or self.DEFAULT_BASE_URL).rstrip("/")
        self.timeout = float(timeout)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

    @staticmethod
    def _extract_retry_delay_seconds(response: httpx.Response, fallback: float, max_wait: float) -> float:
        retry_after = (response.headers.get("retry-after") or "").strip()
        if retry_after:
            try:
                return min(max_wait, max(1.0, float(retry_after)))
            except ValueError:
                pass
        try:
            m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', response.text or "")
            if m:
                return min(max_wait, max(1.0, float(m.group(1)) + 2.0))
        except Exception:
            pass
        return min(max_wait, fallback)

    def _post_with_retry(
        self,
        client: httpx.Client,
        url: str,
        payload: dict[str, Any],
        *,
        max_retries: int = 0,
        max_wait_seconds: float = 65.0,
    ) -> httpx.Response:
        backoff_fallbacks = (25.0, 45.0, 65.0)
        attempt = 0
        while True:
            response = client.post(url, headers=self._headers(), json=payload)
            if response.status_code != 429 or attempt >= max_retries:
                response.raise_for_status()
                return response
            fallback_wait = backoff_fallbacks[min(attempt, len(backoff_fallbacks) - 1)]
            wait_s = self._extract_retry_delay_seconds(response, fallback_wait, max_wait_seconds)
            attempt += 1
            logger.warning(
                "Gemini embeddings hit HTTP 429 (attempt %d/%d); sleeping %.1fs before retry.",
                attempt,
                max_retries,
                wait_s,
            )
            time.sleep(wait_s)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        vectors: list[list[float]] = []

        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.MAX_BATCH_SIZE):
                batch = texts[start : start + self.MAX_BATCH_SIZE]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{self.model}",
                            "content": {"parts": [{"text": text}]},
                            "taskType": "RETRIEVAL_DOCUMENT",
                        }
                        for text in batch
                    ]
                }
                response = self._post_with_retry(
                    client,
                    url,
                    payload,
                    max_retries=3,
                    max_wait_seconds=65.0,
                )
                body = response.json()
                raw_embeddings = body.get("embeddings")
                if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
                    raise ValueError(
                        f"Unexpected Gemini batchEmbedContents response count: "
                        f"expected {len(batch)}, got {len(raw_embeddings) if isinstance(raw_embeddings, list) else type(raw_embeddings).__name__}"
                    )
                for item in raw_embeddings:
                    values = item.get("values") if isinstance(item, dict) else None
                    if not isinstance(values, list) or not values:
                        raise ValueError("Missing embedding values in Gemini batchEmbedContents response")
                    vectors.append([float(v) for v in values])

        return vectors

    def embed_query(self, text: str) -> list[float]:
        url = f"{self.base_url}/models/{self.model}:embedContent"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": "RETRIEVAL_QUERY",
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = self._post_with_retry(client, url, payload, max_retries=0)
            body = response.json()

        embedding = body.get("embedding")
        values = embedding.get("values") if isinstance(embedding, dict) else None
        if not isinstance(values, list) or not values:
            raise ValueError("Missing embedding values in Gemini embedContent response")
        return [float(v) for v in values]


class OpenAICompatibleEmbeddings(Embeddings):
    """OpenAI-compatible /embeddings client using httpx."""

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    MAX_BATCH_SIZE = 100

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "",
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = (model or "text-embedding-3-small").strip()
        self.base_url = self._normalize_base_url(base_url)
        self.timeout = float(timeout)

    @classmethod
    def _normalize_base_url(cls, base_url: str) -> str:
        url = (base_url or "").strip().rstrip("/")
        if not url:
            return cls.DEFAULT_BASE_URL
        suffix = "/embeddings"
        if url.lower().endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
        return url or cls.DEFAULT_BASE_URL

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        url = f"{self.base_url}/embeddings"
        headers = self._headers()
        vectors: list[list[float]] = []

        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.MAX_BATCH_SIZE):
                batch = texts[start : start + self.MAX_BATCH_SIZE]
                payload = {
                    "model": self.model,
                    "input": batch,
                }
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                data = body.get("data")
                if not isinstance(data, list) or len(data) != len(batch):
                    raise ValueError(
                        f"Unexpected OpenAI-compatible embeddings response count: "
                        f"expected {len(batch)}, got {len(data) if isinstance(data, list) else type(data).__name__}"
                    )
                ordered = sorted(
                    enumerate(data),
                    key=lambda pair: int(pair[1].get("index", pair[0])) if isinstance(pair[1], dict) else pair[0],
                )
                for _, item in ordered:
                    emb = item.get("embedding") if isinstance(item, dict) else None
                    if not isinstance(emb, list) or not emb:
                        raise ValueError("Missing embedding vector in OpenAI-compatible response")
                    vectors.append([float(v) for v in emb])

        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HuggingFaceInferenceEmbeddings(Embeddings):
    """HuggingFace Inference Router feature-extraction embeddings client using httpx."""

    DEFAULT_ROUTER_PREFIX = "https://router.huggingface.co/hf-inference/models"
    MAX_BATCH_SIZE = 64

    def __init__(
        self,
        api_key: str,
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        base_url: str = "",
        timeout: float = 20.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.model = (
            model or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        ).strip()
        custom_url = base_url.strip().rstrip("/")
        self.endpoint_url = (
            custom_url
            if custom_url
            else f"{self.DEFAULT_ROUTER_PREFIX}/{self.model}/pipeline/feature-extraction"
        )
        self.timeout = float(timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _mean_pool(token_vectors: list[list[Any]]) -> list[float]:
        if not token_vectors or not isinstance(token_vectors[0], list) or not token_vectors[0]:
            raise ValueError("Empty token embeddings in HuggingFace response")
        dim = len(token_vectors[0])
        sums = [0.0] * dim
        for token_vec in token_vectors:
            if len(token_vec) != dim:
                raise ValueError("Inconsistent token embedding dimensions in HuggingFace response")
            for idx, val in enumerate(token_vec):
                sums[idx] += float(val)
        count = float(len(token_vectors))
        return [total / count for total in sums]

    @classmethod
    def _parse_batch_response(cls, body: Any, expected_count: int) -> list[list[float]]:
        if not isinstance(body, list) or not body:
            raise ValueError("Unexpected empty or non-list HuggingFace embeddings response")

        # 1D response for single-input calls: [dim]
        if isinstance(body[0], (int, float)):
            if expected_count != 1:
                raise ValueError(
                    f"Expected {expected_count} embeddings from HuggingFace, got a single 1D vector"
                )
            return [[float(v) for v in body]]

        # 2D response: [n, dim]
        if isinstance(body[0], list) and body[0] and isinstance(body[0][0], (int, float)):
            if len(body) != expected_count:
                raise ValueError(
                    f"Unexpected HuggingFace 2D embeddings count: expected {expected_count}, got {len(body)}"
                )
            return [[float(v) for v in row] for row in body]

        # 3D response: [n, tokens, dim] -> mean pool across tokens
        if (
            isinstance(body[0], list)
            and body[0]
            and isinstance(body[0][0], list)
        ):
            if len(body) != expected_count:
                raise ValueError(
                    f"Unexpected HuggingFace 3D embeddings count: expected {expected_count}, got {len(body)}"
                )
            return [cls._mean_pool(sample) for sample in body]

        raise ValueError("Unsupported HuggingFace embeddings response shape")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        headers = self._headers()
        vectors: list[list[float]] = []

        with httpx.Client(timeout=self.timeout) as client:
            for start in range(0, len(texts), self.MAX_BATCH_SIZE):
                batch = texts[start : start + self.MAX_BATCH_SIZE]
                payload = {
                    "inputs": batch,
                    "options": {"wait_for_model": True},
                }
                response = client.post(self.endpoint_url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
                vectors.extend(self._parse_batch_response(body, len(batch)))

        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embeddings(settings: Settings) -> Embeddings | None:
    """Construct the configured remote Embeddings provider, or None for BM25-only mode."""
    provider = settings.embedding_provider
    if provider == "none":
        logger.info("Embeddings disabled (EMBEDDING_PROVIDER=none); using BM25-only retrieval.")
        return None
    if provider == "huggingface_local":
        logger.info(
            "EMBEDDING_PROVIDER=huggingface_local is handled by HuggingFaceEmbeddingProvider; "
            "returning None from build_embeddings()."
        )
        return None

    api_key = settings.resolved_embedding_api_key()
    model = settings.resolved_embedding_model()
    base_url = settings.embedding_base_url.strip()
    timeout = settings.embedding_timeout_seconds

    if provider == "gemini":
        if not api_key:
            logger.warning(
                "EMBEDDING_PROVIDER=gemini but GEMINI_API_KEY / EMBEDDING_API_KEY is not set; "
                "falling back to BM25-only retrieval."
            )
            return None
        return GeminiEmbeddings(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )

    if provider == "openai_compatible":
        if not api_key and not base_url:
            logger.warning(
                "EMBEDDING_PROVIDER=openai_compatible requires EMBEDDING_API_KEY "
                "(or a custom EMBEDDING_BASE_URL); falling back to BM25-only retrieval."
            )
            return None
        return OpenAICompatibleEmbeddings(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )

    if provider == "huggingface":
        if not api_key:
            logger.warning(
                "EMBEDDING_PROVIDER=huggingface but HF_TOKEN / EMBEDDING_API_KEY is not set; "
                "falling back to BM25-only retrieval."
            )
            return None
        embeddings: Embeddings = HuggingFaceInferenceEmbeddings(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
        if "e5" in model.lower():
            embeddings = _E5PrefixEmbeddings(embeddings)
        return embeddings

    logger.warning(
        "Unsupported EMBEDDING_PROVIDER=%r; falling back to BM25-only retrieval.",
        provider,
    )
    return None
