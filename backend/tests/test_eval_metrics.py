import asyncio
import errno
import json
import math
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest

from app.core.config import Settings
from app.db.pool import Database
from app.eval.__main__ import (
    _run_cli,
    build_parser,
    parse_csv_ints,
    parse_csv_strategies,
)
from app.eval.metrics import (
    BENCHMARK_END,
    BENCHMARK_START,
    compute_mrr_at_k,
    compute_recall_at_k,
    percentile_ms,
    render_benchmark_markdown,
    spans_overlap,
    update_readme_benchmarks,
    validate_readme_markers,
)
from app.eval.runner import (
    EvalRunner,
    _write_artifacts_sync,
    load_dataset_jsonl,
    parse_dataset_jsonl_text,
)
from app.ingestion.service import IngestionService
from app.main import create_app
from app.providers.base import EmbeddingProvider, LLMProvider, RetrievedChunk
from app.providers.llm import ExtractiveGroundedLLMProvider
from app.retrieval.retriever import HybridRetriever

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"
)
EMBEDDING_DIM = 384


def _make_chunk(
    *,
    chunk_id: str,
    repo_id: str,
    file_path: str,
    start_line: int,
    end_line: int,
    content: str = "def build_job_cache_key(tenant_id, job_id): return f'tf:job:{tenant_id}:{job_id}'",
    symbol_name: str | None = "build_job_cache_key",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        content=content,
        bm25_score=1.5,
        bm25_rank=1,
        vector_score=0.9,
        vector_rank=1,
        rrf_score=0.032,
    )


class _StubEmbeddingProvider(EmbeddingProvider):
    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (EMBEDDING_DIM - 1)


class _RecordingLLMProvider(LLMProvider):
    def __init__(self, response: str | None = None) -> None:
        self._response = response
        self.calls: list[tuple[str, list[RetrievedChunk]]] = []
        self._fallback = ExtractiveGroundedLLMProvider()

    @property
    def name(self) -> str:
        return "recording-llm"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        self.calls.append((query, list(chunks)))
        if self._response is not None:
            return self._response
        return self._fallback.generate(query, chunks)


class _StubIngestionService:
    def __init__(self, state: "_FakeDBState", *, delay: float = 0.0) -> None:
        self._state = state
        self._delay = delay
        self.calls: list[dict[str, Any]] = []
        self.started = asyncio.Event()

    async def ingest_directory(
        self,
        repo_id: UUID,
        directory: Path,
        chunk_sizes: list[int],
        *,
        name: str | None = None,
        source_type: str | None = None,
        source_uri: str | None = None,
        create_if_missing: bool = True,
    ) -> None:
        self.calls.append(
            {
                "repo_id": repo_id,
                "directory": directory,
                "chunk_sizes": list(chunk_sizes),
                "name": name,
                "source_type": source_type,
                "source_uri": source_uri,
                "create_if_missing": create_if_missing,
            }
        )
        self.started.set()
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        now = datetime.now(UTC)
        self._state.repositories[repo_id] = {
            "id": repo_id,
            "name": name or directory.name,
            "source_type": source_type or "local",
            "source_uri": source_uri or str(directory.resolve()),
            "embedding_model": self._state.embedding_model,
            "embedding_dim": self._state.embedding_dim,
            "status": "ready",
            "created_at": now,
            "updated_at": now,
        }
        self._state.corpus_sizes[repo_id] = set(chunk_sizes)


class _StubRetriever:
    def __init__(
        self,
        handler: Any,
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def search(
        self,
        repo_id: UUID,
        query: str,
        strategy: str = "hybrid_rrf",
        top_k: int = 5,
        chunk_size: int = 512,
        rrf_k: int = 60,
        candidate_limit: int = 50,
    ) -> tuple[list[RetrievedChunk], float]:
        self.calls.append(
            {
                "repo_id": repo_id,
                "query": query,
                "strategy": strategy,
                "top_k": top_k,
                "chunk_size": chunk_size,
                "rrf_k": rrf_k,
            }
        )
        return self._handler(repo_id, query, strategy, top_k, chunk_size, rrf_k)


@dataclass
class _FakeDBState:
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = EMBEDDING_DIM
    repositories: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    corpus_sizes: dict[UUID, set[int]] = field(default_factory=dict)
    eval_runs: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    warm_queries: int = 0


class _FakeCursor:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state
        self._rows: list[tuple[Any, ...]] = []

    async def execute(self, query: str, params: Any = None) -> None:
        norm = " ".join(query.split()).upper()
        if norm == "SELECT 1":
            self._state.warm_queries += 1
            self._rows = [(1,)]
        elif "FROM PG_EXTENSION" in norm:
            self._rows = [("0.7.4",)]
        elif "FROM PG_ATTRIBUTE" in norm:
            self._rows = [(f"vector({EMBEDDING_DIM})",)]
        elif "PG_ADVISORY_XACT_LOCK" in norm:
            self._rows = []
        elif "INSERT INTO REPOSITORIES" in norm:
            (
                repo_id,
                name,
                source_type,
                source_uri,
                embedding_model,
                embedding_dim,
            ) = params
            now = datetime.now(UTC)
            self._state.repositories[repo_id] = {
                "id": repo_id,
                "name": name,
                "source_type": source_type,
                "source_uri": source_uri,
                "embedding_model": embedding_model,
                "embedding_dim": embedding_dim,
                "status": "indexing",
                "error_message": None,
                "created_at": now,
                "updated_at": now,
            }
            self._rows = []
        elif "UPDATE REPOSITORIES SET STATUS = 'INDEXING'" in norm:
            now = datetime.now(UTC)
            if len(params) == 3:
                embedding_model, embedding_dim, repo_id = params
                repo = self._state.repositories[repo_id]
                repo["embedding_model"] = embedding_model
                repo["embedding_dim"] = embedding_dim
            else:
                (repo_id,) = params
                repo = self._state.repositories[repo_id]
            repo["status"] = "indexing"
            repo["error_message"] = None
            repo["updated_at"] = now
            self._rows = []
        elif "UPDATE REPOSITORIES SET STATUS = 'FAILED'" in norm:
            error_message, repo_id = params
            repo = self._state.repositories.get(repo_id)
            if repo is not None and repo["status"] == "indexing":
                repo["status"] = "failed"
                repo["error_message"] = error_message
                repo["updated_at"] = datetime.now(UTC)
            self._rows = []
        elif "FROM REPOSITORIES WHERE SOURCE_TYPE = %S AND SOURCE_URI = %S" in norm:
            source_type, source_uri = params
            matches = [
                repo
                for repo in self._state.repositories.values()
                if repo["source_type"] == source_type
                and repo["source_uri"] == source_uri
            ]
            matches.sort(
                key=lambda r: (r["updated_at"], r["created_at"]),
                reverse=True,
            )
            if matches:
                r = matches[0]
                self._rows = [
                    (r["id"], r["status"], r["embedding_model"], r["embedding_dim"])
                ]
            else:
                self._rows = []
        elif "SELECT CHUNK_SIZE_CONFIG FROM CORPUS_STATS WHERE REPO_ID = %S" in norm:
            repo_id = params[0]
            sizes = sorted(self._state.corpus_sizes.get(repo_id, set()))
            self._rows = [(size,) for size in sizes]
        elif "SELECT STATUS FROM REPOSITORIES WHERE ID = %S" in norm:
            repo = self._state.repositories.get(params[0])
            self._rows = [(repo["status"],)] if repo else []
        elif "INSERT INTO EVAL_RUNS" in norm:
            run_id, repo_id, dataset_name, judge_mode, status_val, config_json = params
            now = datetime.now(UTC)
            self._state.eval_runs[run_id] = {
                "id": run_id,
                "repo_id": repo_id,
                "dataset_name": dataset_name,
                "judge_mode": judge_mode,
                "status": status_val,
                "error_message": None,
                "config": json.loads(config_json)
                if isinstance(config_json, str)
                else config_json,
                "summary": None,
                "per_query_results": None,
                "created_at": now,
                "completed_at": None,
            }
            self._rows = []
        elif "UPDATE EVAL_RUNS SET STATUS = 'RUNNING'" in norm:
            repo_id, run_id = params
            run = self._state.eval_runs[run_id]
            run["status"] = "running"
            if repo_id is not None:
                run["repo_id"] = repo_id
            self._rows = []
        elif "UPDATE EVAL_RUNS SET STATUS = 'COMPLETED'" in norm:
            repo_id, judge_mode_val, summary_json, per_query_json, run_id = params
            run = self._state.eval_runs[run_id]
            run["status"] = "completed"
            run["repo_id"] = repo_id
            if judge_mode_val is not None:
                run["judge_mode"] = judge_mode_val
            run["summary"] = (
                json.loads(summary_json)
                if isinstance(summary_json, str)
                else summary_json
            )
            run["per_query_results"] = (
                json.loads(per_query_json)
                if isinstance(per_query_json, str)
                else per_query_json
            )
            run["completed_at"] = datetime.now(UTC)
            self._rows = []
        elif "UPDATE EVAL_RUNS SET STATUS = 'FAILED'" in norm:
            error_message, run_id = params
            run = self._state.eval_runs[run_id]
            run["status"] = "failed"
            run["error_message"] = error_message
            run["completed_at"] = datetime.now(UTC)
            self._rows = []
        elif "FROM EVAL_RUNS ORDER BY CREATED_AT DESC" in norm:
            runs = sorted(
                self._state.eval_runs.values(),
                key=lambda r: r["created_at"],
                reverse=True,
            )
            self._rows = [
                (
                    r["id"],
                    r["repo_id"],
                    r["dataset_name"],
                    r["judge_mode"],
                    r["status"],
                    r["error_message"],
                    r["config"],
                    r["summary"],
                    r["created_at"],
                    r["completed_at"],
                )
                for r in runs
            ]
        elif "FROM EVAL_RUNS WHERE ID = %S" in norm:
            r = self._state.eval_runs.get(params[0])
            if r is None:
                self._rows = []
            else:
                self._rows = [
                    (
                        r["id"],
                        r["repo_id"],
                        r["dataset_name"],
                        r["judge_mode"],
                        r["status"],
                        r["error_message"],
                        r["config"],
                        r["summary"],
                        r["per_query_results"],
                        r["created_at"],
                        r["completed_at"],
                    )
                ]
        else:
            self._rows = []

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


class _FakeConnection:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._state)

    async def execute(self, query: str, params: Any = None) -> None:
        async with self.cursor() as cur:
            await cur.execute(query, params)

    @asynccontextmanager
    async def transaction(self):
        yield


class _FakePool:
    def __init__(self, state: _FakeDBState) -> None:
        self._state = state

    @asynccontextmanager
    async def connection(self):
        yield _FakeConnection(self._state)


class _FakeDatabase:
    def __init__(self, state: _FakeDBState) -> None:
        self.state = state
        self.pool = _FakePool(state)

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def init_schema(self, embedding_dim: int) -> None:
        return None

    async def verify_embedding_dimension(self, expected_dim: int) -> int:
        return expected_dim


def test_recall_and_mrr_calculations() -> None:
    assert compute_recall_at_k([False, True, False, False, False], k=5) == 1.0
    assert compute_recall_at_k([False, False, False, False, False, True], k=5) == 0.0
    assert compute_recall_at_k([], k=5) == 0.0
    assert math.isclose(compute_mrr_at_k([False, False, True, False], k=10), 1.0 / 3.0)
    assert compute_mrr_at_k([False, False], k=10) == 0.0
    assert compute_mrr_at_k([False] * 10 + [True], k=10) == 0.0
    with pytest.raises(ValueError):
        compute_recall_at_k([True], k=0)
    with pytest.raises(ValueError):
        compute_mrr_at_k([True], k=True)


def test_spans_overlap_matching_and_validation() -> None:
    expected = [
        {"file_path": "src/taskflow/cache.py", "start_line": 14, "end_line": 16},
        {"file_path": "docs/runbook.md", "start_line": 5, "end_line": 11},
    ]
    assert spans_overlap("src/taskflow/cache.py", 1, 20, expected) is True
    assert spans_overlap("src/taskflow/cache.py", 16, 30, expected) is True
    assert spans_overlap("./docs/runbook.md", 11, 15, expected) is True
    assert spans_overlap("src/taskflow/cache.py", 17, 30, expected) is False
    assert spans_overlap("src/taskflow/other.py", 14, 16, expected) is False
    assert spans_overlap("src/taskflow/cache.py", 14, 16, []) is False
    with pytest.raises(ValueError):
        spans_overlap("src/taskflow/cache.py", 20, 10, expected)


def test_percentile_ms_linear_interpolation() -> None:
    assert percentile_ms([], 50.0) == 0.0
    assert percentile_ms([12.5], 95.0) == 12.5
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert math.isclose(percentile_ms(values, 50.0), 30.0)
    assert math.isclose(percentile_ms(values, 95.0), 48.0)
    assert math.isclose(percentile_ms(list(reversed(values)), 0.0), 10.0)
    assert math.isclose(percentile_ms(list(reversed(values)), 100.0), 50.0)
    with pytest.raises(ValueError):
        percentile_ms([1.0], 101.0)


def test_render_benchmark_markdown_and_readme_replacement(tmp_path: Path) -> None:
    rows = [
        {
            "chunk_size": 512,
            "strategy": "hybrid_rrf",
            "recall_at_5": 0.925,
            "recall_at_10": 0.975,
            "mrr_at_10": 0.8125,
            "latency_p50_ms": 8.4,
            "latency_p95_ms": 14.9,
            "hallucination_rate": 0.025,
        }
    ]
    md = render_benchmark_markdown(
        rows,
        {
            "dataset_name": "dataset.jsonl",
            "query_count": 40,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_dim": 384,
            "llm_provider": "extractive",
            "judge_mode": "deterministic",
            "rrf_k": 60,
        },
    )
    assert "| Chunk Size | Strategy | Recall@5 | Recall@10 | MRR@10 |" in md
    assert "| 512 | `hybrid_rrf` | 0.925 | 0.975 | 0.812 | 8.4 | 14.9 | 2.5% |" in md or (
        "| 512 | `hybrid_rrf` | 0.925 | 0.975 | 0.813 | 8.4 | 14.9 | 2.5% |" in md
    )
    assert "BAAI/bge-small-en-v1.5" in md

    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n{BENCHMARK_START}\nold content\n{BENCHMARK_END}\nFooter\n",
        encoding="utf-8",
    )
    update_readme_benchmarks(readme, "| 512 | hybrid_rrf | 0.95 |")
    content = readme.read_text(encoding="utf-8")
    assert BENCHMARK_START in content and BENCHMARK_END in content
    assert "| 512 | hybrid_rrf | 0.95 |" in content
    assert "old content" not in content
    assert "# Title" in content and "Footer" in content


def test_update_readme_benchmarks_validates_markers(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("# No markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="BENCHMARK_START"):
        update_readme_benchmarks(readme, "table")

    readme.write_text(f"{BENCHMARK_END}\n{BENCHMARK_START}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="before"):
        update_readme_benchmarks(readme, "table")

    readme.write_text(
        f"{BENCHMARK_START}\n{BENCHMARK_START}\n{BENCHMARK_END}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="multiple"):
        update_readme_benchmarks(readme, "table")
    with pytest.raises(ValueError, match="multiple"):
        validate_readme_markers(readme)


def test_atomic_write_cleans_up_temp_file_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = tmp_path / "README.md"
    original = f"# Title\n{BENCHMARK_START}\noriginal\n{BENCHMARK_END}\n"
    readme.write_text(original, encoding="utf-8")

    def _boom(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("app.eval.metrics.os.replace", _boom)

    with pytest.raises(OSError, match="simulated replace failure"):
        update_readme_benchmarks(readme, "| 512 | hybrid_rrf | 0.95 |")

    assert readme.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []

    results_dir = tmp_path / "results"
    with pytest.raises(OSError, match="simulated replace failure"):
        _write_artifacts_sync(results_dir, {"status": "completed"}, "| row |")
    assert not (results_dir / "latest.json").exists()
    assert not (results_dir / "benchmark.md").exists()
    assert [p.name for p in results_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_atomic_write_falls_back_in_place_on_ebusy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        f"# Title\n{BENCHMARK_START}\nold\n{BENCHMARK_END}\nFooter\n",
        encoding="utf-8",
    )

    def _ebusy(src: Any, dst: Any) -> None:
        raise OSError(errno.EBUSY, "Device or resource busy")

    monkeypatch.setattr("app.eval.metrics.os.replace", _ebusy)

    update_readme_benchmarks(readme, "| 512 | `hybrid_rrf` | 0.950 |")

    updated = readme.read_text(encoding="utf-8")
    assert "| 512 | `hybrid_rrf` | 0.950 |" in updated
    assert "old" not in updated
    assert "# Title" in updated and "Footer" in updated
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_parse_dataset_and_cli_flags(tmp_path: Path) -> None:
    ds_file = tmp_path / "dataset.jsonl"
    ds_file.write_text(
        "\n"
        + json.dumps(
            {
                "id": "q01",
                "question": "Where is cache key built?",
                "category": "exact_symbol",
                "expected_spans": [
                    {"file_path": "src/cache.py", "start_line": 10, "end_line": 12}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = load_dataset_jsonl(ds_file)
    assert len(rows) == 1 and rows[0]["id"] == "q01"

    with pytest.raises(ValueError):
        parse_dataset_jsonl_text("{not valid json")
    with pytest.raises(ValueError):
        parse_dataset_jsonl_text(json.dumps({"id": "q01", "question": "missing spans"}))

    parser = build_parser()
    args = parser.parse_args(
        [
            "--chunk-sizes",
            "256,512",
            "--strategies",
            "bm25,hybrid_rrf",
            "--judge",
            "llm",
            "--rrf-k",
            "40",
            "--update-readme",
        ]
    )
    assert parse_csv_ints(args.chunk_sizes) == [256, 512]
    assert parse_csv_strategies(args.strategies) == ["bm25", "hybrid_rrf"]
    assert args.judge == "llm"
    assert args.rrf_k == 40
    assert args.update_readme is True


async def test_eval_runner_auto_ingests_sweeps_writes_artifacts_and_readme(
    tmp_path: Path,
) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "cache.py").write_text(
        "def build_job_cache_key(tenant_id, job_id):\n    return f'tf:job:{tenant_id}:{job_id}'\n",
        encoding="utf-8",
    )
    dataset_path = tmp_path / "eval" / "dataset.jsonl"
    dataset_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "q01",
                        "question": "Which function builds cache keys?",
                        "category": "exact_symbol",
                        "expected_spans": [
                            {"file_path": "cache.py", "start_line": 1, "end_line": 2}
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "q02",
                        "question": "How are cache keys formatted?",
                        "category": "config_param",
                        "expected_spans": [
                            {"file_path": "cache.py", "start_line": 1, "end_line": 2}
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    readme_path = tmp_path / "README.md"
    readme_path.write_text(
        f"# Demo\n{BENCHMARK_START}\nstale\n{BENCHMARK_END}\nEnd\n",
        encoding="utf-8",
    )

    state = _FakeDBState()
    db = _FakeDatabase(state)
    settings = Settings(embedding_dim=EMBEDDING_DIM)
    ingestion = _StubIngestionService(state)
    llm = _RecordingLLMProvider()

    def _search_handler(
        repo_id: UUID,
        query: str,
        strategy: str,
        top_k: int,
        chunk_size: int,
        rrf_k: int,
    ) -> tuple[list[RetrievedChunk], float]:
        miss = _make_chunk(
            chunk_id="miss",
            repo_id=str(repo_id),
            file_path="other.py",
            start_line=1,
            end_line=2,
            content="unrelated helper function",
            symbol_name="other",
        )
        hit = _make_chunk(
            chunk_id="hit",
            repo_id=str(repo_id),
            file_path="cache.py",
            start_line=1,
            end_line=2,
        )
        if strategy == "hybrid_rrf":
            # Hit at rank 1 for q01 and rank 2 for q02
            ranked = [hit, miss] if "Which" in query else [miss, hit]
            ranked.extend(
                _make_chunk(
                    chunk_id=f"pad-{idx}",
                    repo_id=str(repo_id),
                    file_path=f"pad{idx}.py",
                    start_line=1,
                    end_line=2,
                    content="padding",
                    symbol_name=None,
                )
                for idx in range(10)
            )
            return ranked[:top_k], 5.0 if "Which" in query else 15.0
        # Hit at rank 7 (missed at Recall@5, hit at Recall@10)
        ranked = [
            _make_chunk(
                chunk_id=f"m{idx}",
                repo_id=str(repo_id),
                file_path=f"miss{idx}.py",
                start_line=1,
                end_line=2,
                content="miss content",
                symbol_name=None,
            )
            for idx in range(6)
        ] + [hit]
        return ranked[:top_k], 20.0

    retriever = _StubRetriever(_search_handler)
    runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=settings,
        ingestion_service=ingestion,  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=llm,
        base_dir=tmp_path,
    )

    result = await runner.run_sweep(
        chunk_sizes=[256, 512],
        strategies=["bm25", "hybrid_rrf"],
        judge_mode="deterministic",
        rrf_k=45,
        update_readme=True,
    )

    assert len(ingestion.calls) == 1
    assert ingestion.calls[0]["chunk_sizes"] == [256, 512]
    assert state.warm_queries == 1
    assert all(call["top_k"] == 10 for call in retriever.calls)
    assert all(call["rrf_k"] == 45 for call in retriever.calls)
    assert all(len(chunks) <= 5 for _, chunks in llm.calls)

    assert result["status"] == "completed"
    assert len(result["summary"]) == 4
    hybrid_256 = next(
        row
        for row in result["summary"]
        if row["chunk_size"] == 256 and row["strategy"] == "hybrid_rrf"
    )
    bm25_256 = next(
        row
        for row in result["summary"]
        if row["chunk_size"] == 256 and row["strategy"] == "bm25"
    )
    assert hybrid_256["recall_at_5"] == 1.0
    assert hybrid_256["recall_at_10"] == 1.0
    assert math.isclose(hybrid_256["mrr_at_10"], 0.75)
    assert math.isclose(hybrid_256["latency_p50_ms"], 10.0)
    assert bm25_256["recall_at_5"] == 0.0
    assert bm25_256["recall_at_10"] == 1.0
    assert math.isclose(bm25_256["mrr_at_10"], 1.0 / 7.0, rel_tol=1e-3)

    latest_json = tmp_path / "eval" / "results" / "latest.json"
    benchmark_md = tmp_path / "eval" / "results" / "benchmark.md"
    assert latest_json.is_file()
    assert benchmark_md.is_file()
    saved = json.loads(latest_json.read_text(encoding="utf-8"))
    assert saved["metadata"]["rrf_k"] == 45
    assert len(saved["per_query_results"]) == 8

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "stale" not in readme_text
    assert "`hybrid_rrf`" in readme_text

    # Re-running with already-indexed sizes reuses existing repo without re-ingesting.
    await runner.run_sweep(chunk_sizes=[256], strategies=["hybrid_rrf"])
    assert len(ingestion.calls) == 1

    # Requesting a new chunk size re-ingests merged chunk sizes.
    await runner.run_sweep(chunk_sizes=[1024], strategies=["hybrid_rrf"])
    assert len(ingestion.calls) == 2
    assert ingestion.calls[1]["chunk_sizes"] == [256, 512, 1024]

    # Embedding model mismatch triggers fresh re-ingestion with only requested sizes.
    existing_repo_id = next(iter(state.repositories))
    state.repositories[existing_repo_id]["embedding_model"] = "other-model"
    await runner.run_sweep(chunk_sizes=[512], strategies=["hybrid_rrf"])
    assert len(ingestion.calls) == 3
    assert ingestion.calls[2]["chunk_sizes"] == [512]


async def test_eval_runner_records_failure_when_readme_markers_missing(
    tmp_path: Path,
) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "eval" / "dataset.jsonl").write_text(
        json.dumps(
            {
                "id": "q01",
                "question": "What is x?",
                "expected_spans": [
                    {"file_path": "a.py", "start_line": 1, "end_line": 1}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("# Missing markers\n", encoding="utf-8")

    state = _FakeDBState()
    db = _FakeDatabase(state)
    ingestion = _StubIngestionService(state)
    retriever = _StubRetriever(lambda *args: ([], 1.0))
    runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=ingestion,  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="BENCHMARK_START"):
        await runner.run_sweep(
            chunk_sizes=[256],
            strategies=["bm25"],
            update_readme=True,
        )

    # Preflight marker validation fails fast before ingestion or retrieval.
    assert ingestion.calls == []
    assert retriever.calls == []
    assert len(state.eval_runs) == 1
    run = next(iter(state.eval_runs.values()))
    assert run["status"] == "failed"
    assert "BENCHMARK_START" in (run["error_message"] or "")


async def test_eval_api_async_lifecycle_and_validation(tmp_path: Path) -> None:
    state = _FakeDBState()
    ready_repo_id = uuid4()
    pending_repo_id = uuid4()
    now = datetime.now(UTC)
    state.repositories[ready_repo_id] = {
        "id": ready_repo_id,
        "name": "custom-repo",
        "source_type": "local",
        "source_uri": str(tmp_path),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": EMBEDDING_DIM,
        "status": "ready",
        "created_at": now,
        "updated_at": now,
    }
    state.repositories[pending_repo_id] = {
        **state.repositories[ready_repo_id],
        "id": pending_repo_id,
        "status": "indexing",
    }
    state.corpus_sizes[ready_repo_id] = {512}

    db = _FakeDatabase(state)
    settings = Settings(embedding_dim=EMBEDDING_DIM)
    llm = _RecordingLLMProvider()
    retriever = _StubRetriever(
        lambda repo_id, q, s, k, cs, rrf_k: (
            [
                _make_chunk(
                    chunk_id="c1",
                    repo_id=str(repo_id),
                    file_path="app.py",
                    start_line=1,
                    end_line=5,
                )
            ],
            3.5,
        )
    )
    eval_runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=settings,
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=llm,
        base_dir=tmp_path,
    )
    app = create_app(
        settings=settings,
        db=db,  # type: ignore[arg-type]
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=llm,
        retriever=retriever,  # type: ignore[arg-type]
        eval_runner=eval_runner,
    )

    custom_dataset = json.dumps(
        {
            "id": "q01",
            "question": "Where is build_job_cache_key?",
            "category": "exact_symbol",
            "expected_spans": [{"file_path": "app.py", "start_line": 1, "end_line": 5}],
        }
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            bad_top_k = await client.post(
                "/api/eval/run",
                json={"top_k": 5},
            )
            assert bad_top_k.status_code == 422

            bad_size = await client.post(
                "/api/eval/run",
                json={"chunk_sizes": [0]},
            )
            assert bad_size.status_code == 400

            bad_strategy = await client.post(
                "/api/eval/run",
                json={"strategies": []},
            )
            assert bad_strategy.status_code == 400

            bad_ds = await client.post(
                "/api/eval/run",
                json={"dataset_jsonl": "{broken"},
            )
            assert bad_ds.status_code == 400

            missing_repo = await client.post(
                "/api/eval/run",
                json={"repo_id": str(uuid4())},
            )
            assert missing_repo.status_code == 404

            indexing_repo = await client.post(
                "/api/eval/run",
                json={"repo_id": str(pending_repo_id)},
            )
            assert indexing_repo.status_code == 409

            missing_chunk_size = await client.post(
                "/api/eval/run",
                json={
                    "repo_id": str(ready_repo_id),
                    "chunk_sizes": [256, 512],
                    "strategies": ["hybrid_rrf"],
                    "dataset_jsonl": custom_dataset,
                },
            )
            assert missing_chunk_size.status_code == 400
            assert "256" in missing_chunk_size.json()["detail"]
            assert "512" in missing_chunk_size.json()["detail"]

            accepted = await client.post(
                "/api/eval/run",
                json={
                    "repo_id": str(ready_repo_id),
                    "dataset_jsonl": custom_dataset,
                    "dataset_name": "smoke.jsonl",
                    "chunk_sizes": [512],
                    "strategies": ["hybrid_rrf"],
                    "judge_mode": "deterministic",
                    "rrf_k": 60,
                },
            )
            assert accepted.status_code == 202
            body = accepted.json()
            assert body["status"] == "pending"
            assert body["run_id"] == body["id"]
            run_id = body["run_id"]

            runs_resp = await client.get("/api/eval/runs")
            assert runs_resp.status_code == 200
            runs = runs_resp.json()
            assert len(runs) == 1
            assert runs[0]["id"] == run_id
            assert runs[0]["status"] == "completed"
            assert runs[0]["dataset_name"] == "smoke.jsonl"

            detail_resp = await client.get(f"/api/eval/runs/{run_id}")
            assert detail_resp.status_code == 200
            detail = detail_resp.json()
            assert detail["status"] == "completed"
            assert len(detail["per_query_results"]) == 1
            assert detail["per_query_results"][0]["recall_at_5"] == 1.0

            not_found = await client.get(f"/api/eval/runs/{uuid4()}")
            assert not_found.status_code == 404

    # Ad-hoc API eval runs default write_artifacts=False and do not write canonical artifacts.
    assert not (tmp_path / "eval" / "results" / "latest.json").exists()
    assert not (tmp_path / "eval" / "results" / "benchmark.md").exists()


class _JudgeAwareLLMProvider(LLMProvider):
    def __init__(self, *, answer: str, verdicts: list[str]) -> None:
        self._answer = answer
        self._verdicts = verdicts
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return "judge-aware-test-llm"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        self.calls.append(query)
        if "Evaluate each numbered claim" in query:
            return json.dumps({"verdicts": self._verdicts})
        return self._answer


class _DeterministicHashEmbeddingProvider(EmbeddingProvider):
    """Fast local bag-of-words hashed unit-vector embeddings for Postgres tests."""

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * EMBEDDING_DIM
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for token in tokens:
            idx = (
                sum(ord(ch) * (pos + 1) for pos, ch in enumerate(token))
                % EMBEDDING_DIM
            )
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _can_connect_postgres() -> bool:
    try:
        with psycopg.connect(TEST_DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


async def test_eval_runner_llm_judge_mode(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "cache.py").write_text(
        "def build_key(tenant_id):\n    return f'tf:{tenant_id}'\n",
        encoding="utf-8",
    )
    (tmp_path / "eval" / "dataset.jsonl").write_text(
        json.dumps(
            {
                "id": "q01",
                "question": "How is the key built?",
                "expected_spans": [
                    {"file_path": "cache.py", "start_line": 1, "end_line": 2}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    state = _FakeDBState()
    db = _FakeDatabase(state)
    llm = _JudgeAwareLLMProvider(
        answer=(
            "The build_key function formats tenant keys [cache.py:L1-L2]. "
            "It also rotates secrets every hour."
        ),
        verdicts=["SUPPORTED", "UNSUPPORTED"],
    )
    retriever = _StubRetriever(
        lambda repo_id, q, s, k, cs, rrf_k: (
            [
                _make_chunk(
                    chunk_id="c1",
                    repo_id=str(repo_id),
                    file_path="cache.py",
                    start_line=1,
                    end_line=2,
                    content="def build_key(tenant_id):\n    return f'tf:{tenant_id}'",
                    symbol_name="build_key",
                )
            ],
            4.2,
        )
    )
    runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=llm,
        base_dir=tmp_path,
    )

    result = await runner.run_sweep(
        chunk_sizes=[256],
        strategies=["hybrid_rrf"],
        judge_mode="llm",
        top_k=10,
    )

    assert len(llm.calls) == 2
    assert "Evaluate each numbered claim" in llm.calls[1]
    assert result["metadata"]["judge_mode"] == "llm"
    per_query = result["per_query_results"][0]
    assert per_query["judge_mode"] == "llm"
    assert per_query["total_claims"] == 2
    assert per_query["unsupported_claims"] == 1
    assert math.isclose(per_query["hallucination_rate"], 0.5)
    assert math.isclose(result["summary"][0]["hallucination_rate"], 0.5)


async def test_eval_runner_write_artifacts_false_preserves_existing_files(
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "eval" / "results"
    results_dir.mkdir(parents=True)
    latest_json = results_dir / "latest.json"
    benchmark_md = results_dir / "benchmark.md"
    latest_json.write_text('{"canonical": true}\n', encoding="utf-8")
    benchmark_md.write_text("# canonical benchmark\n", encoding="utf-8")

    state = _FakeDBState()
    repo_id = uuid4()
    now = datetime.now(UTC)
    state.repositories[repo_id] = {
        "id": repo_id,
        "name": "custom-repo",
        "source_type": "local",
        "source_uri": str(tmp_path),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": EMBEDDING_DIM,
        "status": "ready",
        "created_at": now,
        "updated_at": now,
    }
    state.corpus_sizes[repo_id] = {512}

    custom_dataset = json.dumps(
        {
            "id": "q01",
            "question": "Where is build_job_cache_key?",
            "expected_spans": [{"file_path": "app.py", "start_line": 1, "end_line": 5}],
        }
    )
    runner = EvalRunner(
        db=_FakeDatabase(state),  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=_StubRetriever(
            lambda rid, *args: (
                [
                    _make_chunk(
                        chunk_id="c1",
                        repo_id=str(rid),
                        file_path="app.py",
                        start_line=1,
                        end_line=5,
                    )
                ],
                2.0,
            )
        ),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    result = await runner.run_sweep(
        repo_id=repo_id,
        chunk_sizes=[512],
        strategies=["hybrid_rrf"],
        dataset_jsonl=custom_dataset,
        write_artifacts=False,
    )
    assert result["status"] == "completed"
    assert latest_json.read_text(encoding="utf-8") == '{"canonical": true}\n'
    assert benchmark_md.read_text(encoding="utf-8") == "# canonical benchmark\n"


async def test_eval_runner_validates_explicit_repo_chunk_sizes(tmp_path: Path) -> None:
    state = _FakeDBState()
    repo_id = uuid4()
    now = datetime.now(UTC)
    state.repositories[repo_id] = {
        "id": repo_id,
        "name": "single-size-repo",
        "source_type": "local",
        "source_uri": str(tmp_path),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": EMBEDDING_DIM,
        "status": "ready",
        "created_at": now,
        "updated_at": now,
    }
    state.corpus_sizes[repo_id] = {512}
    custom_dataset = json.dumps(
        {
            "id": "q01",
            "question": "Where is build_job_cache_key?",
            "expected_spans": [{"file_path": "app.py", "start_line": 1, "end_line": 5}],
        }
    )
    retriever = _StubRetriever(lambda *args: ([], 1.0))
    runner = EvalRunner(
        db=_FakeDatabase(state),  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    with pytest.raises(ValueError, match=r"\[256\].*\[512\]"):
        await runner.run_sweep(
            repo_id=repo_id,
            chunk_sizes=[256, 512],
            strategies=["bm25"],
            dataset_jsonl=custom_dataset,
            write_artifacts=False,
        )
    assert retriever.calls == []
    run = next(iter(state.eval_runs.values()))
    assert run["status"] == "failed"
    assert "256" in (run["error_message"] or "")
    assert "512" in (run["error_message"] or "")


async def test_eval_runner_effective_judge_mode_falls_back_to_deterministic(
    tmp_path: Path,
) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "cache.py").write_text(
        "def build_key(tenant_id):\n    return f'tf:{tenant_id}'\n",
        encoding="utf-8",
    )
    (tmp_path / "eval" / "dataset.jsonl").write_text(
        json.dumps(
            {
                "id": "q01",
                "question": "How is the key built?",
                "expected_spans": [
                    {"file_path": "cache.py", "start_line": 1, "end_line": 2}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    state = _FakeDBState()
    retriever = _StubRetriever(
        lambda repo_id, *args: (
            [
                _make_chunk(
                    chunk_id="c1",
                    repo_id=str(repo_id),
                    file_path="cache.py",
                    start_line=1,
                    end_line=2,
                    content="def build_key(tenant_id):\n    return f'tf:{tenant_id}'",
                    symbol_name="build_key",
                )
            ],
            3.0,
        )
    )
    runner = EvalRunner(
        db=_FakeDatabase(state),  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=retriever,  # type: ignore[arg-type]
        llm_provider=ExtractiveGroundedLLMProvider(),
        base_dir=tmp_path,
    )

    result = await runner.run_sweep(
        chunk_sizes=[256],
        strategies=["hybrid_rrf"],
        judge_mode="llm",
        write_artifacts=False,
    )
    assert result["metadata"]["judge_mode"] == "deterministic"
    assert result["metadata"]["requested_judge_mode"] == "llm"
    assert result["per_query_results"][0]["judge_mode"] == "deterministic"
    stored_run = state.eval_runs[UUID(result["run_id"])]
    assert stored_run["judge_mode"] == "deterministic"


async def test_eval_top_k_minimum_enforced_in_runner_and_cli(tmp_path: Path) -> None:
    state = _FakeDBState()
    db = _FakeDatabase(state)
    runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=_StubRetriever(lambda *args: ([], 1.0)),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="top_k"):
        await runner.run_sweep(
            chunk_sizes=[256],
            strategies=["bm25"],
            top_k=9,
            persist=False,
        )

    args = build_parser().parse_args(["--top-k", "5"])
    with pytest.raises(ValueError, match="top_k"):
        await _run_cli(args)


async def test_ensure_corpus_repo_rejects_indexing_repo(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "a.py").write_text("x = 1\n", encoding="utf-8")

    state = _FakeDBState()
    repo_id = uuid4()
    now = datetime.now(UTC)
    state.repositories[repo_id] = {
        "id": repo_id,
        "name": "eval-corpus",
        "source_type": "local",
        "source_uri": str(corpus_dir.resolve()),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dim": EMBEDDING_DIM,
        "status": "indexing",
        "created_at": now,
        "updated_at": now,
    }
    ingestion = _StubIngestionService(state)
    runner = EvalRunner(
        db=_FakeDatabase(state),  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=ingestion,  # type: ignore[arg-type]
        retriever=_StubRetriever(lambda *args: ([], 1.0)),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    with pytest.raises(RuntimeError, match="currently indexing"):
        await runner.ensure_corpus_repo([256])
    assert ingestion.calls == []


async def test_ensure_corpus_repo_serializes_concurrent_calls(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "a.py").write_text("x = 1\n", encoding="utf-8")

    state = _FakeDBState()
    db = _FakeDatabase(state)
    settings = Settings(embedding_dim=EMBEDDING_DIM)
    ingestion = _StubIngestionService(state, delay=0.05)
    runner = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=settings,
        ingestion_service=ingestion,  # type: ignore[arg-type]
        retriever=_StubRetriever(lambda *args: ([], 1.0)),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    # Same-process concurrent calls serialize on _corpus_lock: only one ingestion runs.
    repo_id_1, repo_id_2 = await asyncio.gather(
        runner.ensure_corpus_repo([256]),
        runner.ensure_corpus_repo([256]),
    )
    assert repo_id_1 == repo_id_2
    assert len(ingestion.calls) == 1
    assert ingestion.calls[0]["create_if_missing"] is False
    assert len(state.repositories) == 1

    # Cross-process simulation: a second EvalRunner sees the committed 'indexing'
    # claim immediately while the first caller is mid-ingestion and fails fast.
    state.repositories.clear()
    state.corpus_sizes.clear()
    ingestion_slow = _StubIngestionService(state, delay=0.05)
    runner_a = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=settings,
        ingestion_service=ingestion_slow,  # type: ignore[arg-type]
        retriever=_StubRetriever(lambda *args: ([], 1.0)),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )
    ingestion_b = _StubIngestionService(state)
    runner_b = EvalRunner(
        db=db,  # type: ignore[arg-type]
        settings=settings,
        ingestion_service=ingestion_b,  # type: ignore[arg-type]
        retriever=_StubRetriever(lambda *args: ([], 1.0)),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )
    task_a = asyncio.create_task(runner_a.ensure_corpus_repo([256]))
    await ingestion_slow.started.wait()
    with pytest.raises(RuntimeError, match="currently indexing"):
        await runner_b.ensure_corpus_repo([256])
    repo_id_a = await task_a
    assert len(ingestion_slow.calls) == 1
    assert ingestion_b.calls == []
    assert list(state.repositories) == [repo_id_a]


async def test_eval_runner_aggregates_unrounded_floats(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "a.py").write_text("x = 1\n", encoding="utf-8")
    latencies = [10.001, 10.001, 10.001, 10.001, 10.0051]
    rows = [
        json.dumps(
            {
                "id": f"q0{idx}",
                "question": f"query {idx}",
                "expected_spans": [
                    {"file_path": "a.py", "start_line": 1, "end_line": 1}
                ],
            }
        )
        for idx in range(len(latencies))
    ]
    (tmp_path / "eval" / "dataset.jsonl").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )

    state = _FakeDBState()
    call_idx = 0

    def _handler(
        repo_id: UUID,
        query: str,
        strategy: str,
        top_k: int,
        chunk_size: int,
        rrf_k: int,
    ) -> tuple[list[RetrievedChunk], float]:
        nonlocal call_idx
        ms = latencies[call_idx]
        call_idx += 1
        hit = _make_chunk(
            chunk_id="hit",
            repo_id=str(repo_id),
            file_path="a.py",
            start_line=1,
            end_line=1,
            content="x = 1",
            symbol_name=None,
        )
        return [hit], ms

    runner = EvalRunner(
        db=_FakeDatabase(state),  # type: ignore[arg-type]
        settings=Settings(embedding_dim=EMBEDDING_DIM),
        ingestion_service=_StubIngestionService(state),  # type: ignore[arg-type]
        retriever=_StubRetriever(_handler),  # type: ignore[arg-type]
        llm_provider=_RecordingLLMProvider(),
        base_dir=tmp_path,
    )

    result = await runner.run_sweep(
        chunk_sizes=[256],
        strategies=["bm25"],
        persist=False,
    )
    summary_row = result["summary"][0]
    # Pre-rounded values [10.0, 10.0, 10.0, 10.0, 10.01] would give p95=10.01;
    # unrounded values give p95=10.00428 -> 10.0.
    assert summary_row["latency_p95_ms"] == 10.0
    assert result["per_query_results"][-1]["retrieval_ms"] == 10.01


async def test_pg_eval_runs_lifecycle_and_mini_sweep(tmp_path: Path) -> None:
    if not _can_connect_postgres():
        pytest.skip(f"PostgreSQL unavailable at {TEST_DATABASE_URL}")

    corpus_dir = tmp_path / "eval" / "corpus"
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "billing.py").write_text(
        "def calculate_invoice_total(subtotal_cents, tax_rate):\n"
        "    return int(round(subtotal_cents * (1.0 + tax_rate)))\n",
        encoding="utf-8",
    )
    (corpus_dir / "retries.py").write_text(
        "def compute_retry_backoff_seconds(attempt_index):\n"
        "    return min(60, 2 ** attempt_index)\n",
        encoding="utf-8",
    )
    (tmp_path / "eval" / "dataset.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "pg-q1",
                        "question": "Where is calculate_invoice_total defined?",
                        "category": "exact_symbol",
                        "expected_spans": [
                            {"file_path": "billing.py", "start_line": 1, "end_line": 2}
                        ],
                    }
                ),
                json.dumps(
                    {
                        "id": "pg-q2",
                        "question": "How does compute_retry_backoff_seconds work?",
                        "category": "exact_symbol",
                        "expected_spans": [
                            {"file_path": "retries.py", "start_line": 1, "end_line": 2}
                        ],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    settings = Settings(
        database_url=TEST_DATABASE_URL,
        embedding_provider="local",
        embedding_model="deterministic-hash-test",
        embedding_dim=EMBEDDING_DIM,
    )
    db = Database(TEST_DATABASE_URL, min_size=1, max_size=4)
    await db.open()
    created_run_ids: list[UUID] = []
    created_repo_ids: list[UUID] = []
    try:
        await db.init_schema(EMBEDDING_DIM)
        await db.verify_embedding_dimension(EMBEDDING_DIM)

        embedder = _DeterministicHashEmbeddingProvider()
        llm = _RecordingLLMProvider()
        ingestion = IngestionService(
            db=db,
            embedding_provider=embedder,
            settings=settings,
        )
        retriever = HybridRetriever(db=db, embedding_provider=embedder)
        runner = EvalRunner(
            db=db,
            settings=settings,
            ingestion_service=ingestion,
            retriever=retriever,
            llm_provider=llm,
            base_dir=tmp_path,
        )

        # 1. Exercise eval_runs insert/update/query directly.
        manual_run_id = await runner.create_run_record(
            repo_id=None,
            dataset_name="manual-smoke.jsonl",
            judge_mode="deterministic",
            config={"chunk_sizes": [256], "strategies": ["bm25"]},
            status="pending",
        )
        created_run_ids.append(manual_run_id)
        await runner.mark_run_running(manual_run_id)

        repo_id = await runner.ensure_corpus_repo([256])
        created_repo_ids.append(repo_id)

        await runner.mark_run_completed(
            manual_run_id,
            repo_id=repo_id,
            summary={"rows": [], "metadata": {"note": "pg-test"}},
            per_query_results=[{"query_id": "manual-q1"}],
        )
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status, repo_id, summary, per_query_results, completed_at "
                "FROM eval_runs WHERE id = %s",
                (manual_run_id,),
            )
            row = await cur.fetchone()
        assert row is not None
        assert row[0] == "completed"
        assert row[1] == repo_id
        assert row[2]["metadata"]["note"] == "pg-test"
        assert row[3] == [{"query_id": "manual-q1"}]
        assert row[4] is not None

        # 2. Exercise a real mini-sweep against PostgreSQL.
        sweep_result = await runner.run_sweep(
            chunk_sizes=[256],
            strategies=["bm25", "vector", "hybrid_rrf"],
            judge_mode="deterministic",
            top_k=10,
            persist=True,
        )
        sweep_run_id = UUID(sweep_result["run_id"])
        created_run_ids.append(sweep_run_id)
        sweep_repo_id = UUID(sweep_result["repo_id"])
        if sweep_repo_id not in created_repo_ids:
            created_repo_ids.append(sweep_repo_id)

        assert sweep_repo_id == repo_id
        assert sweep_result["status"] == "completed"
        assert len(sweep_result["summary"]) == 3
        for summary_row in sweep_result["summary"]:
            assert summary_row["recall_at_5"] == 1.0
            assert summary_row["recall_at_10"] == 1.0
            assert summary_row["mrr_at_10"] == 1.0

        # 3. Query persisted runs through the FastAPI eval endpoints.
        app = create_app(
            settings=settings,
            db=db,
            embedding_provider=embedder,
            llm_provider=llm,
            retriever=retriever,
            eval_runner=runner,
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                runs_resp = await client.get("/api/eval/runs")
                assert runs_resp.status_code == 200
                run_ids = {item["id"] for item in runs_resp.json()}
                assert str(manual_run_id) in run_ids
                assert str(sweep_run_id) in run_ids

                detail_resp = await client.get(f"/api/eval/runs/{sweep_run_id}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert detail["status"] == "completed"
                assert len(detail["per_query_results"]) == 6
    finally:
        async with (
            await psycopg.AsyncConnection.connect(TEST_DATABASE_URL) as conn,
            conn.transaction(),
        ):
            for rid in created_run_ids:
                await conn.execute("DELETE FROM eval_runs WHERE id = %s", (rid,))
            for rep_id in created_repo_ids:
                await conn.execute("DELETE FROM repositories WHERE id = %s", (rep_id,))
        await db.close()
