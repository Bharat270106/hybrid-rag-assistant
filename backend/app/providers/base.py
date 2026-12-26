from abc import ABC, abstractmethod
from typing import Any

import httpx
from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """Retrieved code or documentation chunk with hybrid ranking diagnostics."""

    chunk_id: str
    repo_id: str
    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    content: str
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    vector_score: float = 0.0
    vector_rank: int | None = None
    rrf_score: float = 0.0

    @property
    def citation(self) -> str:
        """Return the canonical line-exact citation tag for this chunk."""
        return f"[{self.file_path}:L{self.start_line}-L{self.end_line}]"


class EmbeddingProvider(ABC):
    """Abstract base class for text embedding providers."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the fixed output embedding vector dimension."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a batch of document strings."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a single search query."""


class LLMProvider(ABC):
    """Abstract base class for grounded answer generation providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the identifier of the active LLM provider."""

    @abstractmethod
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate an answer strictly grounded in the retrieved chunks."""


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Send a JSON POST request and return the parsed JSON response object."""
    merged_headers = {"Content-Type": "application/json"}
    if headers:
        merged_headers.update(headers)
    with httpx.Client(timeout=timeout, transport=transport) as client:
        response = client.post(url, headers=merged_headers, json=payload)
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object from {url}, got {type(data).__name__}")
    return data
