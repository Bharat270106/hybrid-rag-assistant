import asyncio
import math
import re
import time
from typing import Any, Literal
from uuid import UUID

from app.db.pool import Database
from app.providers.base import EmbeddingProvider, RetrievedChunk
from app.retrieval.sql_queries import (
    BM25_B,
    BM25_K1,
    BM25_QUERY,
    HYBRID_RRF_NO_LEXICAL_QUERY,
    HYBRID_RRF_QUERY,
    VECTOR_QUERY,
)

RetrievalStrategy = Literal["hybrid_rrf", "bm25", "vector"]

_VALID_STRATEGIES = frozenset({"hybrid_rrf", "bm25", "vector"})
# Match ASCII alphanumeric/identifier tokens while ignoring underscore-only dividers like "___".
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]*[A-Za-z0-9][A-Za-z0-9_]*")


def build_or_tsquery_text(query: str) -> str:
    """Sanitize a raw query into a safe OR-joined PostgreSQL tsquery string."""
    tokens = list(dict.fromkeys(_TOKEN_RE.findall(query)))
    return " | ".join(tokens)


def compute_rrf(
    bm25_rank: int | None,
    vector_rank: int | None,
    rrf_k: int = 60,
) -> float:
    """Compute Reciprocal Rank Fusion score from optional 1-based lexical and vector ranks."""
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 0:
        raise ValueError(f"rrf_k must be a non-negative integer, got {rrf_k!r}")
    if bm25_rank is not None and (
        isinstance(bm25_rank, bool) or not isinstance(bm25_rank, int) or bm25_rank <= 0
    ):
        raise ValueError(f"bm25_rank must be a positive integer or None, got {bm25_rank!r}")
    if vector_rank is not None and (
        isinstance(vector_rank, bool) or not isinstance(vector_rank, int) or vector_rank <= 0
    ):
        raise ValueError(f"vector_rank must be a positive integer or None, got {vector_rank!r}")

    score = 0.0
    if bm25_rank is not None:
        score += 1.0 / (rrf_k + bm25_rank)
    if vector_rank is not None:
        score += 1.0 / (rrf_k + vector_rank)
    return score


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _format_vector_literal(vector: list[float], expected_dim: int) -> str:
    if len(vector) != expected_dim:
        raise RuntimeError(
            f"Query embedding vector dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )
    parts: list[str] = []
    for value in vector:
        num = float(value)
        if not math.isfinite(num):
            raise RuntimeError("Embedding provider returned non-finite float value")
        parts.append(repr(num))
    return "[" + ",".join(parts) + "]"


def _row_to_chunk(row: tuple[Any, ...]) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(row[0]),
        repo_id=str(row[1]),
        file_path=str(row[2]),
        start_line=int(row[3]),
        end_line=int(row[4]),
        symbol_name=str(row[5]) if row[5] is not None else None,
        content=str(row[6]),
        bm25_score=float(row[7]),
        bm25_rank=int(row[8]) if row[8] is not None else None,
        vector_score=float(row[9]),
        vector_rank=int(row[10]) if row[10] is not None else None,
        rrf_score=float(row[11]),
    )


class HybridRetriever:
    """Executes BM25, pgvector cosine HNSW, or single-SQL RRF hybrid retrieval in PostgreSQL."""

    def __init__(self, db: Database, embedding_provider: EmbeddingProvider) -> None:
        self._db = db
        self._embedding_provider = embedding_provider

    async def search(
        self,
        repo_id: UUID,
        query: str,
        strategy: RetrievalStrategy = "hybrid_rrf",
        top_k: int = 5,
        chunk_size: int = 512,
        rrf_k: int = 60,
        candidate_limit: int = 50,
    ) -> tuple[list[RetrievedChunk], float]:
        """Run retrieval for a repository and return ranked chunks plus DB retrieval latency (ms)."""
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy {strategy!r}; expected one of {sorted(_VALID_STRATEGIES)}"
            )
        _validate_positive_int(top_k, "top_k")
        _validate_positive_int(chunk_size, "chunk_size")
        _validate_positive_int(candidate_limit, "candidate_limit")
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 0:
            raise ValueError(f"rrf_k must be a non-negative integer, got {rrf_k!r}")

        effective_candidate_limit = max(candidate_limit, top_k)
        tsquery_text = build_or_tsquery_text(query) if strategy != "vector" else ""

        if strategy == "bm25" and not tsquery_text:
            started_at = time.perf_counter()
            return [], (time.perf_counter() - started_at) * 1000.0

        params: dict[str, Any] = {
            "repo_id": repo_id,
            "chunk_size": chunk_size,
            "candidate_limit": effective_candidate_limit,
            "top_k": top_k,
        }

        if strategy in ("vector", "hybrid_rrf"):
            query_vector = await asyncio.to_thread(self._embedding_provider.embed_query, query)
            params["query_vec"] = _format_vector_literal(
                query_vector, self._embedding_provider.dimension
            )

        if strategy == "bm25":
            sql = BM25_QUERY
            params.update(
                {
                    "tsquery_text": tsquery_text,
                    "query_terms_text": tsquery_text.replace(" | ", " "),
                    "bm25_k1": BM25_K1,
                    "bm25_b": BM25_B,
                    "bm25_shortlist_limit": max(effective_candidate_limit * 4, 200),
                }
            )
        elif strategy == "vector":
            sql = VECTOR_QUERY
        elif tsquery_text:
            sql = HYBRID_RRF_QUERY
            params.update(
                {
                    "tsquery_text": tsquery_text,
                    "query_terms_text": tsquery_text.replace(" | ", " "),
                    "bm25_k1": BM25_K1,
                    "bm25_b": BM25_B,
                    "bm25_shortlist_limit": max(effective_candidate_limit * 4, 200),
                    "rrf_k": rrf_k,
                }
            )
        else:
            sql = HYBRID_RRF_NO_LEXICAL_QUERY
            params["rrf_k"] = rrf_k

        started_at = time.perf_counter()
        async with self._db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, params)
            rows = await cur.fetchall()
        retrieval_ms = (time.perf_counter() - started_at) * 1000.0

        return [_row_to_chunk(row) for row in rows], retrieval_ms
