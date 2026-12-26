import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from app.core.config import Settings
from app.db.pool import Database
from app.eval.metrics import (
    _atomic_write_text,
    compute_mrr_at_k,
    compute_recall_at_k,
    percentile_ms,
    render_benchmark_markdown,
    spans_overlap,
    update_readme_benchmarks,
    validate_readme_markers,
)
from app.ingestion.service import IngestionService, normalize_chunk_sizes
from app.providers.base import LLMProvider
from app.retrieval.grounding import JudgeMode, verify_grounding
from app.retrieval.retriever import HybridRetriever, RetrievalStrategy

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZES: tuple[int, ...] = (256, 512, 1024)
DEFAULT_STRATEGIES: tuple[RetrievalStrategy, ...] = ("bm25", "vector", "hybrid_rrf")
_VALID_STRATEGIES = frozenset(DEFAULT_STRATEGIES)
_VALID_JUDGE_MODES = frozenset({"deterministic", "llm"})


def resolve_default_base_dir() -> Path:
    """Resolve the root directory containing eval/ and README.md locally or inside Docker."""
    resolved = Path(__file__).resolve()
    candidates: list[Path] = []
    if len(resolved.parents) > 2:
        candidates.append(resolved.parents[2])
    if len(resolved.parents) > 3:
        candidates.append(resolved.parents[3])
    candidates.append(Path.cwd())

    for candidate in candidates:
        if (candidate / "eval").is_dir():
            return candidate
    if len(resolved.parents) > 3:
        return resolved.parents[3]
    return Path.cwd()


def normalize_strategies(strategies: list[RetrievalStrategy]) -> list[RetrievalStrategy]:
    """Validate and deduplicate retrieval strategies while preserving order."""
    if not strategies:
        raise ValueError("strategies must contain at least one strategy")
    deduped: list[RetrievalStrategy] = []
    seen: set[str] = set()
    for strategy in strategies:
        if strategy not in _VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy {strategy!r}; expected one of {sorted(_VALID_STRATEGIES)}"
            )
        if strategy not in seen:
            seen.add(strategy)
            deduped.append(strategy)
    return deduped


def parse_dataset_jsonl_text(
    raw_text: str,
    *,
    source_label: str = "inline",
) -> list[dict[str, Any]]:
    """Parse and validate evaluation dataset rows from JSONL text."""
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {source_label} line {line_no}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise TypeError(f"{source_label} line {line_no} must be a JSON object")

        row_id = parsed.get("id")
        question = parsed.get("question")
        expected_spans = parsed.get("expected_spans")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"{source_label} line {line_no} missing non-empty 'id'")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"{source_label} line {line_no} missing non-empty 'question'"
            )
        if not isinstance(expected_spans, list) or not expected_spans:
            raise ValueError(
                f"{source_label} line {line_no} missing non-empty 'expected_spans'"
            )
        for span in expected_spans:
            if not isinstance(span, dict):
                raise TypeError(
                    f"{source_label} line {line_no} contains non-object span"
                )
            file_path = span.get("file_path")
            start_line = span.get("start_line")
            end_line = span.get("end_line")
            if not isinstance(file_path, str) or not file_path.strip():
                raise ValueError(
                    f"{source_label} line {line_no} span missing 'file_path'"
                )
            if (
                isinstance(start_line, bool)
                or not isinstance(start_line, int)
                or isinstance(end_line, bool)
                or not isinstance(end_line, int)
                or start_line <= 0
                or end_line < start_line
            ):
                raise ValueError(
                    f"{source_label} line {line_no} span has invalid line range: {span!r}"
                )
        rows.append(parsed)

    if not rows:
        raise ValueError(f"Evaluation dataset {source_label} contains no records")
    return rows


def load_dataset_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load and validate an evaluation JSONL dataset from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    return parse_dataset_jsonl_text(
        path.read_text(encoding="utf-8"),
        source_label=str(path),
    )


def _write_artifacts_sync(
    results_dir: Path,
    latest_payload: dict[str, Any],
    markdown_block: str,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        results_dir / "latest.json",
        json.dumps(latest_payload, indent=2) + "\n",
    )
    _atomic_write_text(
        results_dir / "benchmark.md",
        markdown_block.strip() + "\n",
    )


class EvalRunner:
    """Runs chunk-size x strategy retrieval and grounding benchmarks with DB persistence."""

    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        ingestion_service: IngestionService,
        retriever: HybridRetriever,
        llm_provider: LLMProvider,
        base_dir: Path | None = None,
        corpus_dir: Path | None = None,
        dataset_path: Path | None = None,
        results_dir: Path | None = None,
        readme_path: Path | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._ingestion_service = ingestion_service
        self._retriever = retriever
        self._llm_provider = llm_provider

        resolved_base = base_dir or resolve_default_base_dir()
        self.base_dir = resolved_base
        self.corpus_dir = corpus_dir or (resolved_base / "eval" / "corpus")
        self.dataset_path = dataset_path or (resolved_base / "eval" / "dataset.jsonl")
        self.results_dir = results_dir or (resolved_base / "eval" / "results")
        self.readme_path = readme_path or (resolved_base / "README.md")
        self._corpus_lock = asyncio.Lock()

    async def create_run_record(
        self,
        *,
        run_id: UUID | None = None,
        repo_id: UUID | None,
        dataset_name: str,
        judge_mode: JudgeMode,
        config: dict[str, Any],
        status: str = "pending",
    ) -> UUID:
        """Insert a tracking row in eval_runs and return its UUID."""
        resolved_id = run_id or uuid4()
        async with self._db.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO eval_runs (
                    id, repo_id, dataset_name, judge_mode, status, config
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    resolved_id,
                    repo_id,
                    dataset_name,
                    judge_mode,
                    status,
                    json.dumps(config),
                ),
            )
        return resolved_id

    async def mark_run_running(
        self, run_id: UUID, *, repo_id: UUID | None = None
    ) -> None:
        """Transition an eval_runs record to running status."""
        async with self._db.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                UPDATE eval_runs
                SET status = 'running',
                    repo_id = COALESCE(%s, repo_id),
                    error_message = NULL
                WHERE id = %s
                """,
                (repo_id, run_id),
            )

    async def mark_run_completed(
        self,
        run_id: UUID,
        *,
        repo_id: UUID,
        summary: dict[str, Any],
        per_query_results: list[dict[str, Any]],
        judge_mode: JudgeMode | None = None,
    ) -> None:
        """Persist completed benchmark summary and per-query results in eval_runs."""
        async with self._db.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                UPDATE eval_runs
                SET status = 'completed',
                    repo_id = %s,
                    judge_mode = COALESCE(%s, judge_mode),
                    error_message = NULL,
                    summary = %s::jsonb,
                    per_query_results = %s::jsonb,
                    completed_at = now()
                WHERE id = %s
                """,
                (
                    repo_id,
                    judge_mode,
                    json.dumps(summary),
                    json.dumps(per_query_results),
                    run_id,
                ),
            )

    async def mark_run_failed(self, run_id: UUID, error_message: str) -> None:
        """Record failure status and truncated error message for an eval_runs row."""
        truncated = error_message[:2000]
        try:
            async with self._db.pool.connection() as conn, conn.transaction():
                await conn.execute(
                    """
                    UPDATE eval_runs
                    SET status = 'failed',
                        error_message = %s,
                        completed_at = now()
                    WHERE id = %s
                    """,
                    (truncated, run_id),
                )
        except Exception:
            logger.exception("Failed to record failed status for eval run %s", run_id)

    async def _mark_repo_failed(self, repo_id: UUID, error_message: str) -> None:
        truncated = error_message[:2000]
        try:
            async with self._db.pool.connection() as conn, conn.transaction():
                await conn.execute(
                    """
                    UPDATE repositories
                    SET status = 'failed',
                        error_message = %s,
                        updated_at = now()
                    WHERE id = %s AND status = 'indexing'
                    """,
                    (truncated, repo_id),
                )
        except Exception:
            logger.exception("Failed to record failed status for repo %s", repo_id)

    async def ensure_corpus_repo(self, chunk_sizes: list[int]) -> UUID:
        """Reuse an indexed eval/corpus repo when compatible, or ingest/re-index it."""
        if not self.corpus_dir.is_dir():
            raise FileNotFoundError(
                f"Evaluation corpus directory not found: {self.corpus_dir}"
            )
        corpus_uri = str(self.corpus_dir.resolve())

        async with self._corpus_lock:
            async with (
                self._db.pool.connection() as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"eval-corpus:{corpus_uri}",),
                )
                await cur.execute(
                    """
                    SELECT id, status, embedding_model, embedding_dim
                    FROM repositories
                    WHERE source_type = %s AND source_uri = %s
                    ORDER BY updated_at DESC, created_at DESC
                    LIMIT 1
                    FOR UPDATE
                    """,
                    ("local", corpus_uri),
                )
                existing = await cur.fetchone()

                if existing is not None:
                    repo_id = existing[0]
                    status = str(existing[1])
                    if status == "indexing":
                        raise RuntimeError(
                            "Corpus repository is currently indexing; retry shortly"
                        )
                    embedding_model = str(existing[2])
                    embedding_dim = int(existing[3])
                    model_matches = (
                        embedding_model == self._settings.embedding_model
                        and embedding_dim == self._settings.embedding_dim
                    )
                    if status == "ready" and model_matches:
                        await cur.execute(
                            """
                            SELECT chunk_size_config
                            FROM corpus_stats
                            WHERE repo_id = %s
                            """,
                            (repo_id,),
                        )
                        indexed_sizes = {int(row[0]) for row in await cur.fetchall()}
                        if set(chunk_sizes).issubset(indexed_sizes):
                            return repo_id
                        target_sizes = sorted(indexed_sizes | set(chunk_sizes))
                        await cur.execute(
                            """
                            UPDATE repositories
                            SET status = 'indexing',
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = %s
                            """,
                            (repo_id,),
                        )
                    else:
                        target_sizes = list(chunk_sizes)
                        await cur.execute(
                            """
                            UPDATE repositories
                            SET status = 'indexing',
                                embedding_model = %s,
                                embedding_dim = %s,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = %s
                            """,
                            (
                                self._settings.embedding_model,
                                self._settings.embedding_dim,
                                repo_id,
                            ),
                        )
                else:
                    repo_id = uuid4()
                    target_sizes = list(chunk_sizes)
                    await cur.execute(
                        """
                        INSERT INTO repositories (
                            id, name, source_type, source_uri,
                            embedding_model, embedding_dim, status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, 'indexing')
                        """,
                        (
                            repo_id,
                            "eval-corpus",
                            "local",
                            corpus_uri,
                            self._settings.embedding_model,
                            self._settings.embedding_dim,
                        ),
                    )

            try:
                await self._ingestion_service.ingest_directory(
                    repo_id,
                    self.corpus_dir,
                    target_sizes,
                    name="eval-corpus",
                    source_type="local",
                    source_uri=corpus_uri,
                    create_if_missing=False,
                )
            except Exception as exc:
                await self._mark_repo_failed(repo_id, str(exc))
                raise
            return repo_id

    async def _verify_target_repo_ready(
        self, repo_id: UUID, chunk_sizes: list[int]
    ) -> None:
        async with self._db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status FROM repositories WHERE id = %s",
                (repo_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise LookupError(f"Repository not found: {repo_id}")
            repo_status = str(row[0])
            if repo_status != "ready":
                raise ValueError(
                    f"Repository {repo_id} is not ready (status: {repo_status})"
                )
            await cur.execute(
                """
                SELECT chunk_size_config
                FROM corpus_stats
                WHERE repo_id = %s
                ORDER BY chunk_size_config
                """,
                (repo_id,),
            )
            indexed_sizes = sorted({int(item[0]) for item in await cur.fetchall()})
        missing_sizes = [size for size in chunk_sizes if size not in indexed_sizes]
        if missing_sizes:
            raise ValueError(
                f"Repository {repo_id} is missing requested chunk_sizes {missing_sizes}; "
                f"indexed chunk_sizes: {indexed_sizes}"
            )

    async def _warm_pool(self) -> None:
        async with self._db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT 1")
            await cur.fetchone()

    async def run_sweep(
        self,
        *,
        chunk_sizes: list[int] | None = None,
        strategies: list[RetrievalStrategy] | None = None,
        judge_mode: JudgeMode = "deterministic",
        rrf_k: int = 60,
        top_k: int = 10,
        context_top_k: int = 5,
        repo_id: UUID | None = None,
        dataset_jsonl: str | None = None,
        dataset_name: str | None = None,
        update_readme: bool = False,
        write_artifacts: bool = True,
        run_id: UUID | None = None,
        persist: bool = True,
    ) -> dict[str, Any]:
        """Run a chunk_size x strategy evaluation sweep and persist results/artifacts."""
        active_run_id = run_id or uuid4()
        tracked = False

        try:
            resolved_sizes = normalize_chunk_sizes(
                list(DEFAULT_CHUNK_SIZES) if chunk_sizes is None else list(chunk_sizes)
            )
            resolved_strategies = normalize_strategies(
                list(DEFAULT_STRATEGIES) if strategies is None else list(strategies)
            )
            if judge_mode not in _VALID_JUDGE_MODES:
                raise ValueError(
                    f"Unsupported judge_mode {judge_mode!r}; expected one of {sorted(_VALID_JUDGE_MODES)}"
                )
            if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 0:
                raise ValueError(f"rrf_k must be a non-negative integer, got {rrf_k!r}")
            if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 10:
                raise ValueError(f"top_k must be an integer >= 10, got {top_k!r}")
            if (
                isinstance(context_top_k, bool)
                or not isinstance(context_top_k, int)
                or context_top_k <= 0
            ):
                raise ValueError(
                    f"context_top_k must be a positive integer, got {context_top_k!r}"
                )

            resolved_dataset_name = (
                (dataset_name or "").strip()
                or ("custom" if dataset_jsonl is not None else self.dataset_path.name)
            )
            config = {
                "chunk_sizes": resolved_sizes,
                "strategies": resolved_strategies,
                "rrf_k": rrf_k,
                "top_k": top_k,
                "context_top_k": context_top_k,
                "update_readme": update_readme,
            }

            if persist:
                if run_id is None:
                    await self.create_run_record(
                        run_id=active_run_id,
                        repo_id=repo_id,
                        dataset_name=resolved_dataset_name,
                        judge_mode=judge_mode,
                        config=config,
                        status="running",
                    )
                else:
                    await self.mark_run_running(active_run_id, repo_id=repo_id)
                tracked = True

            if update_readme:
                await asyncio.to_thread(validate_readme_markers, self.readme_path)

            if dataset_jsonl is not None:
                dataset = parse_dataset_jsonl_text(
                    dataset_jsonl, source_label=resolved_dataset_name
                )
            else:
                dataset = await asyncio.to_thread(load_dataset_jsonl, self.dataset_path)

            if repo_id is not None:
                await self._verify_target_repo_ready(repo_id, resolved_sizes)
                target_repo_id = repo_id
            else:
                target_repo_id = await self.ensure_corpus_repo(resolved_sizes)

            await self._warm_pool()

            summary_rows: list[dict[str, Any]] = []
            per_query_results: list[dict[str, Any]] = []

            for chunk_size in resolved_sizes:
                for strategy in resolved_strategies:
                    raw_recalls_5: list[float] = []
                    raw_recalls_10: list[float] = []
                    raw_mrrs_10: list[float] = []
                    raw_latencies: list[float] = []
                    raw_hallucinations: list[float] = []
                    for row in dataset:
                        chunks, retrieval_ms = await self._retriever.search(
                            repo_id=target_repo_id,
                            query=row["question"],
                            strategy=strategy,
                            top_k=top_k,
                            chunk_size=chunk_size,
                            rrf_k=rrf_k,
                        )
                        hits = [
                            spans_overlap(
                                chunk.file_path,
                                chunk.start_line,
                                chunk.end_line,
                                row["expected_spans"],
                            )
                            for chunk in chunks
                        ]
                        recall_5 = compute_recall_at_k(hits, 5)
                        recall_10 = compute_recall_at_k(hits, 10)
                        mrr_10 = compute_mrr_at_k(hits, 10)
                        raw_retrieval_ms = float(retrieval_ms)

                        context_chunks = chunks[:context_top_k]
                        answer = await asyncio.to_thread(
                            self._llm_provider.generate,
                            row["question"],
                            context_chunks,
                        )
                        if judge_mode == "llm":
                            grounding = await asyncio.to_thread(
                                verify_grounding,
                                answer,
                                context_chunks,
                                judge_mode=judge_mode,
                                llm_provider=self._llm_provider,
                            )
                        else:
                            grounding = verify_grounding(
                                answer,
                                context_chunks,
                                judge_mode=judge_mode,
                                llm_provider=self._llm_provider,
                            )
                        raw_hallucination_rate = float(grounding.hallucination_rate)

                        raw_recalls_5.append(recall_5)
                        raw_recalls_10.append(recall_10)
                        raw_mrrs_10.append(mrr_10)
                        raw_latencies.append(raw_retrieval_ms)
                        raw_hallucinations.append(raw_hallucination_rate)

                        record = {
                            "query_id": row["id"],
                            "category": row.get("category", "general"),
                            "chunk_size": chunk_size,
                            "strategy": strategy,
                            "question": row["question"],
                            "recall_at_5": recall_5,
                            "recall_at_10": recall_10,
                            "mrr_at_10": round(mrr_10, 4),
                            "retrieval_ms": round(raw_retrieval_ms, 2),
                            "hallucination_rate": grounding.hallucination_rate,
                            "judge_mode": grounding.judge_mode,
                            "total_claims": grounding.total_claims,
                            "unsupported_claims": grounding.unsupported_claims,
                            "fabricated_citations": grounding.fabricated_citations,
                            "hit_ranks": [
                                rank for rank, is_hit in enumerate(hits, start=1) if is_hit
                            ],
                            "top_citations": [
                                chunk.citation for chunk in context_chunks
                            ],
                            "answer": answer,
                        }
                        per_query_results.append(record)

                    n = len(raw_recalls_5)
                    summary_rows.append(
                        {
                            "chunk_size": chunk_size,
                            "strategy": strategy,
                            "query_count": n,
                            "recall_at_5": round(sum(raw_recalls_5) / n, 4),
                            "recall_at_10": round(sum(raw_recalls_10) / n, 4),
                            "mrr_at_10": round(sum(raw_mrrs_10) / n, 4),
                            "latency_p50_ms": round(percentile_ms(raw_latencies, 50.0), 2),
                            "latency_p95_ms": round(percentile_ms(raw_latencies, 95.0), 2),
                            "hallucination_rate": round(
                                sum(raw_hallucinations) / n,
                                4,
                            ),
                        }
                    )

            effective_judge_mode: JudgeMode = (
                "llm"
                if any(r["judge_mode"] == "llm" for r in per_query_results)
                else "deterministic"
            )
            metadata = {
                "run_id": str(active_run_id),
                "repo_id": str(target_repo_id),
                "dataset_name": resolved_dataset_name,
                "query_count": len(dataset),
                "chunk_sizes": resolved_sizes,
                "strategies": resolved_strategies,
                "rrf_k": rrf_k,
                "top_k": top_k,
                "context_top_k": context_top_k,
                "judge_mode": effective_judge_mode,
                "requested_judge_mode": judge_mode,
                "embedding_provider": self._settings.embedding_provider,
                "embedding_model": self._settings.embedding_model,
                "embedding_dim": self._settings.embedding_dim,
                "llm_provider": self._llm_provider.name,
                "completed_at": datetime.now(UTC).isoformat(),
            }
            markdown_block = render_benchmark_markdown(summary_rows, metadata)
            latest_payload = {
                "run_id": str(active_run_id),
                "repo_id": str(target_repo_id),
                "status": "completed",
                "metadata": metadata,
                "summary": summary_rows,
                "per_query_results": per_query_results,
            }

            if update_readme:
                await asyncio.to_thread(
                    update_readme_benchmarks, self.readme_path, markdown_block
                )

            if write_artifacts:
                await asyncio.to_thread(
                    _write_artifacts_sync,
                    self.results_dir,
                    latest_payload,
                    markdown_block,
                )

            if persist:
                await self.mark_run_completed(
                    active_run_id,
                    repo_id=target_repo_id,
                    judge_mode=effective_judge_mode,
                    summary={"rows": summary_rows, "metadata": metadata},
                    per_query_results=per_query_results,
                )

            return {**latest_payload, "markdown": markdown_block}
        except Exception as exc:
            if persist and (tracked or run_id is not None):
                await self.mark_run_failed(active_run_id, str(exc))
            raise

    async def execute_run_job(self, run_id: UUID, **kwargs: Any) -> None:
        """Background-task wrapper that executes a persisted eval sweep and logs failures."""
        try:
            await self.run_sweep(run_id=run_id, persist=True, **kwargs)
        except Exception:
            logger.exception("Evaluation run %s failed", run_id)
