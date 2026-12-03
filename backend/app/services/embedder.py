import math
from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI, OpenAI

from app.config import get_settings
from app.core.circuit_breaker import CircuitBreaker, CircuitBreakerOpenError

embedding_breaker = CircuitBreaker(
    name="openai-embeddings",
    failure_threshold=5,
    reset_timeout_seconds=30.0,
)


class EmbeddingError(RuntimeError):
    pass


def _validated_embedding(values: Any, dimensions: int) -> list[float]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise EmbeddingError("Embedding provider returned an invalid vector")
    if len(values) != dimensions:
        raise EmbeddingError(
            f"Embedding dimension mismatch: expected {dimensions}, got {len(values)}"
        )
    try:
        embedding = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise EmbeddingError("Embedding provider returned non-numeric values") from exc
    if not all(math.isfinite(value) for value in embedding) or not any(embedding):
        raise EmbeddingError("Embedding provider returned an invalid vector")
    return embedding


def _embedding_items(response: Any, expected_count: int) -> list[Any]:
    try:
        items = response.data
    except AttributeError as exc:
        raise EmbeddingError("Embedding provider response is missing vectors") from exc
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise EmbeddingError("Embedding provider returned an invalid response")
    if len(items) != expected_count:
        raise EmbeddingError("Embedding provider returned an incomplete response")
    return list(items)


def _embedding_values(item: Any) -> Any:
    try:
        return item.embedding
    except AttributeError as exc:
        raise EmbeddingError("Embedding provider response is missing a vector") from exc


class Embedder:
    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.EMBEDDING_MODEL
        self.dimensions = settings.EMBEDDING_DIM
        self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Embedding input must not be empty")
        try:
            embedding_breaker.allow_request()
            response = await self._client.embeddings.create(
                model=self.model,
                input=text,
                dimensions=self.dimensions,
            )
            item = _embedding_items(response, 1)[0]
            result = _validated_embedding(_embedding_values(item), self.dimensions)
        except CircuitBreakerOpenError as exc:
            raise EmbeddingError(str(exc)) from exc
        except Exception:
            embedding_breaker.record_failure()
            raise
        embedding_breaker.record_success()
        return result

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Embedding input must not be empty")
        try:
            embedding_breaker.allow_request()
            response = await self._client.embeddings.create(
                model=self.model,
                input=texts,
                dimensions=self.dimensions,
            )
            items = _embedding_items(response, len(texts))
            try:
                ordered = sorted(items, key=lambda item: item.index)
                indexes = [item.index for item in ordered]
            except (AttributeError, TypeError) as exc:
                raise EmbeddingError("Embedding provider response has invalid indexes") from exc
            if indexes != list(range(len(texts))):
                raise EmbeddingError("Embedding provider returned invalid vector indexes")
            result = [
                _validated_embedding(_embedding_values(item), self.dimensions)
                for item in ordered
            ]
        except CircuitBreakerOpenError as exc:
            raise EmbeddingError(str(exc)) from exc
        except Exception:
            embedding_breaker.record_failure()
            raise
        embedding_breaker.record_success()
        return result

    async def embed(self, text: str) -> list[float]:
        return await self.embed_text(text)

    async def get_embedding(self, text: str) -> list[float]:
        return await self.embed_text(text)


EmbeddingService = Embedder


class SyncEmbedder:
    def __init__(self) -> None:
        settings = get_settings()
        self.model = settings.EMBEDDING_MODEL
        self.dimensions = settings.EMBEDDING_DIM
        self._client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def embed_text(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingError("Embedding input must not be empty")
        try:
            embedding_breaker.allow_request()
            response = self._client.embeddings.create(
                model=self.model,
                input=text,
                dimensions=self.dimensions,
            )
            item = _embedding_items(response, 1)[0]
            result = _validated_embedding(_embedding_values(item), self.dimensions)
        except CircuitBreakerOpenError as exc:
            raise EmbeddingError(str(exc)) from exc
        except Exception:
            embedding_breaker.record_failure()
            raise
        embedding_breaker.record_success()
        return result


_embedder: Embedder | None = None


def _get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
    return _embedder


async def embed_text(text: str) -> list[float]:
    return await _get_embedder().embed_text(text)