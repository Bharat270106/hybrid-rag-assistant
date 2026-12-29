import asyncio
import time
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field, StrictInt, field_validator

from app.db.pool import Database
from app.providers.base import LLMProvider, RetrievedChunk
from app.retrieval.grounding import HallucinationCheck, JudgeMode, verify_grounding
from app.retrieval.retriever import HybridRetriever, RetrievalStrategy

router = APIRouter(prefix="/api", tags=["query"])


class QueryRequest(BaseModel):
    """Request payload for hybrid RAG retrieval, generation, and grounding check."""

    repo_id: UUID
    query: str = Field(..., max_length=2000)
    strategy: RetrievalStrategy = "hybrid_rrf"
    top_k: StrictInt = Field(default=5, ge=1, le=50)
    chunk_size: StrictInt = Field(default=512, gt=0)
    rrf_k: StrictInt = Field(default=60, ge=0)
    judge_mode: JudgeMode = "deterministic"

    @field_validator("query")
    @classmethod
    def _validate_non_empty_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace-only")
        return stripped


class QueryResponse(BaseModel):
    """Response payload containing generated answer, retrieved chunks, timings, and grounding check."""

    answer: str
    citations: list[RetrievedChunk]
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    hallucination_check: HallucinationCheck


def _get_query_deps(
    request: Request,
) -> tuple[Database, HybridRetriever, LLMProvider]:
    return (
        request.app.state.db,
        request.app.state.retriever,
        request.app.state.llm_provider,
    )


@router.post("/query", response_model=QueryResponse)
async def query_repository(
    payload: QueryRequest,
    request: Request,
) -> QueryResponse:
    """Retrieve relevant chunks, generate a cited answer, and verify citation grounding."""
    total_started_at = time.perf_counter()
    db, retriever, llm_provider = _get_query_deps(request)

    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT status, error_message FROM repositories WHERE id = %s",
            (payload.repo_id,),
        )
        row = await cur.fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository not found: {payload.repo_id}",
        )

    repo_status = str(row[0])
    if repo_status != "ready":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Repository {payload.repo_id} is not ready (status: {repo_status})",
        )

    chunks, retrieval_ms = await retriever.search(
        repo_id=payload.repo_id,
        query=payload.query,
        strategy=payload.strategy,
        top_k=payload.top_k,
        chunk_size=payload.chunk_size,
        rrf_k=payload.rrf_k,
    )

    gen_started_at = time.perf_counter()
    answer = await asyncio.to_thread(llm_provider.generate, payload.query, chunks)
    generation_ms = (time.perf_counter() - gen_started_at) * 1000.0

    if payload.judge_mode == "llm":
        hallucination_check = await asyncio.to_thread(
            verify_grounding,
            answer,
            chunks,
            payload.judge_mode,
            llm_provider,
        )
    else:
        hallucination_check = verify_grounding(
            answer,
            chunks,
            judge_mode=payload.judge_mode,
            llm_provider=llm_provider,
        )

    total_ms = (time.perf_counter() - total_started_at) * 1000.0
    return QueryResponse(
        answer=answer,
        citations=chunks,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        total_ms=total_ms,
        hallucination_check=hallucination_check,
    )
