import os
from pathlib import Path
from typing import Any

import httpx

from app.core.config import Settings
from app.providers.base import EmbeddingProvider, post_json

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


class FastEmbedProvider(EmbeddingProvider):
    """Local CPU ONNX embedding provider backed lazily by fastembed."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        cache_dir: str | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self._model_name = model_name
        self._dimension = dimension
        self._cache_dir = cache_dir
        self._model: Any = None

    @property
    def dimension(self) -> int:
        """Return the configured embedding vector dimension."""
        return self._dimension

    def _get_model(self) -> Any:
        """Lazily import and initialize fastembed.TextEmbedding."""
        if self._model is None:
            if self._cache_dir:
                cache_root = Path(self._cache_dir)
                hf_root = cache_root / "hf"
                hf_root.mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("FASTEMBED_CACHE_PATH", str(cache_root))
                os.environ.setdefault("HF_HOME", str(hf_root))
                os.environ.setdefault("HF_HUB_CACHE", str(hf_root / "hub"))
                os.environ.setdefault("HF_XET_CACHE", str(hf_root / "xet"))
                os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))
                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

            from fastembed import TextEmbedding

            kwargs: dict[str, Any] = {"model_name": self._model_name}
            if self._cache_dir:
                kwargs["cache_dir"] = self._cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents locally with fastembed."""
        if not texts:
            return []
        model = self._get_model()
        vectors = [
            vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]
            for vec in model.embed(texts)
        ]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings from fastembed, received {len(vectors)}"
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string locally with fastembed."""
        return self.embed_documents([text])[0]


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """HTTP embedding provider targeting OpenAI-compatible /embeddings endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise ValueError("base_url must not be empty")
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")

        self._endpoint = f"{cleaned_url}/embeddings"
        self._model = model
        self._dimension = dimension
        self._api_key = api_key
        self._timeout = timeout
        self._transport = transport

    @property
    def dimension(self) -> int:
        """Return the configured embedding vector dimension."""
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Post texts to the configured OpenAI-compatible /embeddings endpoint."""
        if not texts:
            return []

        headers = (
            {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        )
        payload = post_json(
            self._endpoint,
            {"model": self._model, "input": texts},
            headers=headers,
            timeout=self._timeout,
            transport=self._transport,
        )

        raw_data = payload.get("data")
        if not isinstance(raw_data, list) or not raw_data:
            raise RuntimeError("Embedding response missing non-empty 'data' list")

        indexed = sorted(
            enumerate(raw_data),
            key=lambda pair: (
                pair[1].get("index", pair[0]) if isinstance(pair[1], dict) else pair[0]
            ),
        )
        vectors = [
            [float(x) for x in item["embedding"]]
            for _, item in indexed
            if isinstance(item, dict) and "embedding" in item
        ]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Expected {len(texts)} embeddings from {self._endpoint}, received {len(vectors)}"
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string via the /embeddings endpoint."""
        return self.embed_documents([text])[0]


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider from application settings."""
    provider = settings.embedding_provider.strip().lower()

    if provider == "fastembed":
        return FastEmbedProvider(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
            cache_dir=settings.fastembed_cache_path,
        )

    if provider in {"openai_compatible", "openai"}:
        base_url = settings.embedding_base_url
        if provider == "openai_compatible" and not base_url:
            raise ValueError(
                "EMBEDDING_BASE_URL is required for openai_compatible embedding provider"
            )
        return OpenAICompatibleEmbeddingProvider(
            base_url=base_url or _DEFAULT_OPENAI_BASE_URL,
            model=settings.embedding_model,
            dimension=settings.embedding_dim,
            api_key=settings.embedding_api_key,
        )

    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider!r}")
