from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field, StrictInt

from app.api.security import require_admin_key
from app.core.config import Settings
from app.db.pool import Database
from app.eval.runner import (
    DEFAULT_CHUNK_SIZES,
    DEFAULT_STRATEGIES,
    EvalRunner,
    normalize_strategies,
    parse_dataset_jsonl_text,
)
from app.ingestion.service import normalize_chunk_sizes
from app.retrieval.grounding import JudgeMode
from app.retrieval.retriever import RetrievalStrategy

router = APIRouter(prefix="/api/eval", tags=["evaluation"])


class EvalRunRequest(BaseModel):
    """Request payload for triggering an asynchronous evaluation benchmark sweep."""

    chunk_sizes: list[StrictInt] = Field(
        default_factory=lambda: list(DEFAULT_CHUNK_SIZES)
    )
    strategies: list[RetrievalStrategy] = Field(
        default_factory=lambda: list(DEFAULT_STRATEGIES)
    )
    judge_mode: JudgeMode = "deterministic"
    rrf_k: StrictInt = Field(default=60, ge=0)
    top_k: StrictInt = Field(default=10, ge=10, le=50)
    repo_id: UUID | None = None
    dataset_jsonl: str | None = None
    dataset_name: str | None = None
    update_readme: bool = False
    write_artifacts: bool = False


class EvalRunAcceptedResponse(BaseModel):
    """Immediate 202 response returned when an evaluation run is queued."""

    run_id: str
    id: str
    status: str
    repo_id: str | None
    dataset_name: str
    judge_mode: str
    config: dict[str, Any]


class EvalRunSummaryResponse(BaseModel):
    """Summary metadata for a stored evaluation benchmark run."""

    id: str
    run_id: str
    repo_id: str | None
    dataset_name: str
    judge_mode: str
    status: str
    error_message: str | None
    config: dict[str, Any]
    summary: dict[str, Any] | list[dict[str, Any]] | None
    created_at: str
    completed_at: str | None


class EvalRunDetailResponse(EvalRunSummaryResponse):
    """Full stored evaluation run including per-query retrieval and grounding metrics."""

    per_query_results: list[dict[str, Any]] | None


def _serialize_timestamp(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _row_to_summary(row: tuple[Any, ...]) -> EvalRunSummaryResponse:
    run_id = str(row[0])
    created_at = _serialize_timestamp(row[8]) or ""
    return EvalRunSummaryResponse(
        id=run_id,
        run_id=run_id,
        repo_id=str(row[1]) if row[1] is not None else None,
        dataset_name=str(row[2]),
        judge_mode=str(row[3]),
        status=str(row[4]),
        error_message=str(row[5]) if row[5] is not None else None,
        config=row[6] if isinstance(row[6], dict) else {},
        summary=row[7],
        created_at=created_at,
        completed_at=_serialize_timestamp(row[9]),
    )


def _get_eval_deps(request: Request) -> tuple[Database, EvalRunner]:
    return request.app.state.db, request.app.state.eval_runner


@router.post(
    "/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=EvalRunAcceptedResponse,
    dependencies=[Depends(require_admin_key)],
)
async def trigger_eval_run(
    payload: EvalRunRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> EvalRunAcceptedResponse:
    """Create a pending evaluation run record and execute the sweep asynchronously."""
    db, eval_runner = _get_eval_deps(request)

    try:
        chunk_sizes = normalize_chunk_sizes(payload.chunk_sizes)
        strategies = normalize_strategies(payload.strategies)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    dataset_name = (
        (payload.dataset_name or "").strip()
        or ("custom" if payload.dataset_jsonl is not None else eval_runner.dataset_path.name)
    )
    if payload.dataset_jsonl is not None:
        try:
            parse_dataset_jsonl_text(
                payload.dataset_jsonl,
                source_label=dataset_name,
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    if payload.repo_id is not None:
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status FROM repositories WHERE id = %s",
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
            await cur.execute(
                """
                SELECT chunk_size_config
                FROM corpus_stats
                WHERE repo_id = %s
                ORDER BY chunk_size_config
                """,
                (payload.repo_id,),
            )
            indexed_sizes = sorted({int(item[0]) for item in await cur.fetchall()})
        missing_sizes = [size for size in chunk_sizes if size not in indexed_sizes]
        if missing_sizes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Repository {payload.repo_id} is missing requested chunk_sizes "
                    f"{missing_sizes}; indexed chunk_sizes: {indexed_sizes}"
                ),
            )

    config = {
        "chunk_sizes": chunk_sizes,
        "strategies": strategies,
        "rrf_k": payload.rrf_k,
        "top_k": payload.top_k,
        "context_top_k": 5,
        "update_readme": payload.update_readme,
    }
    run_id = await eval_runner.create_run_record(
        repo_id=payload.repo_id,
        dataset_name=dataset_name,
        judge_mode=payload.judge_mode,
        config=config,
        status="pending",
    )
    settings: Settings | None = getattr(request.app.state, "settings", None)
    run_status = "pending"
    if settings and settings.run_jobs_inline:
        await eval_runner.execute_run_job(
            run_id,
            chunk_sizes=chunk_sizes,
            strategies=strategies,
            judge_mode=payload.judge_mode,
            rrf_k=payload.rrf_k,
            top_k=payload.top_k,
            repo_id=payload.repo_id,
            dataset_jsonl=payload.dataset_jsonl,
            dataset_name=dataset_name,
            update_readme=payload.update_readme,
            write_artifacts=payload.write_artifacts,
        )
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT status FROM eval_runs WHERE id = %s", (run_id,))
            row = await cur.fetchone()
        run_status = str(row[0]) if row else "failed"
    else:
        background_tasks.add_task(
            eval_runner.execute_run_job,
            run_id,
            chunk_sizes=chunk_sizes,
            strategies=strategies,
            judge_mode=payload.judge_mode,
            rrf_k=payload.rrf_k,
            top_k=payload.top_k,
            repo_id=payload.repo_id,
            dataset_jsonl=payload.dataset_jsonl,
            dataset_name=dataset_name,
            update_readme=payload.update_readme,
            write_artifacts=payload.write_artifacts,
        )
    run_id_str = str(run_id)
    return EvalRunAcceptedResponse(
        run_id=run_id_str,
        id=run_id_str,
        status=run_status,
        repo_id=str(payload.repo_id) if payload.repo_id is not None else None,
        dataset_name=dataset_name,
        judge_mode=payload.judge_mode,
        config=config,
    )


@router.get("/runs", response_model=list[EvalRunSummaryResponse])
async def list_eval_runs(request: Request) -> list[EvalRunSummaryResponse]:
    """List evaluation runs ordered by creation timestamp descending."""
    db, _ = _get_eval_deps(request)
    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT id, repo_id, dataset_name, judge_mode, status,
                   error_message, config, summary, created_at, completed_at
            FROM eval_runs
            ORDER BY created_at DESC
            """
        )
        rows = await cur.fetchall()
    return [_row_to_summary(row) for row in rows]


@router.get("/runs/{run_id}", response_model=EvalRunDetailResponse)
async def get_eval_run(run_id: UUID, request: Request) -> EvalRunDetailResponse:
    """Return full metadata, summary, and per-query results for one evaluation run."""
    db, _ = _get_eval_deps(request)
    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT id, repo_id, dataset_name, judge_mode, status,
                   error_message, config, summary, per_query_results,
                   created_at, completed_at
            FROM eval_runs
            WHERE id = %s
            """,
            (run_id,),
        )
        row = await cur.fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evaluation run not found: {run_id}",
        )
    run_id_str = str(row[0])
    return EvalRunDetailResponse(
        id=run_id_str,
        run_id=run_id_str,
        repo_id=str(row[1]) if row[1] is not None else None,
        dataset_name=str(row[2]),
        judge_mode=str(row[3]),
        status=str(row[4]),
        error_message=str(row[5]) if row[5] is not None else None,
        config=row[6] if isinstance(row[6], dict) else {},
        summary=row[7],
        per_query_results=row[8],
        created_at=_serialize_timestamp(row[9]) or "",
        completed_at=_serialize_timestamp(row[10]),
    )
