import json
import math
import os
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Self
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest

from app.core.config import Settings
from app.db.pool import Database
from app.main import create_app
from app.providers.base import EmbeddingProvider, LLMProvider, RetrievedChunk
from app.providers.llm import ExtractiveGroundedLLMProvider
from app.retrieval import HybridRetriever
from app.retrieval.grounding import HallucinationCheck, verify_grounding

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"
)
EMBEDDING_DIM = 384


def _sample_chunk(
    *,
    chunk_id: str = "c1",
    repo_id: str = "r1",
    file_path: str = "app/auth.py",
    start_line: int = 10,
    end_line: int = 20,
    symbol_name: str | None = "verify",
    content: str = "def verify(token): return True",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        repo_id=repo_id,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        symbol_name=symbol_name,
        content=content,
        bm25_score=1.0,
        bm25_rank=1,
        vector_score=0.9,
        vector_rank=1,
        rrf_score=0.03,
    )


def _unit_vec(weights: dict[int, float], dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    for idx, val in weights.items():
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    assert norm > 0.0
    return [v / norm for v in vec]


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(repr(v) for v in vec) + "]"


def _can_connect_postgres() -> bool:
    try:
        with psycopg.connect(TEST_DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


class _StubEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_unit_vec({0: 1.0}, self._dim) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return _unit_vec({0: 1.0}, self._dim)


class _StubLLMProvider(LLMProvider):
    def __init__(self, response: str = "ok") -> None:
        self._response = response
        self.calls: list[tuple[str, list[RetrievedChunk], int]] = []

    @property
    def name(self) -> str:
        return "stub-llm"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        self.calls.append((query, chunks, threading.get_ident()))
        return self._response


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk], latency_ms: float = 4.2) -> None:
        self._chunks = chunks
        self._latency_ms = latency_ms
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
        return list(self._chunks[:top_k]), self._latency_ms


@dataclass
class _RepoRowState:
    repositories: dict[UUID, dict[str, Any]] = field(default_factory=dict)


class _FakeRepoCursor:
    def __init__(self, state: _RepoRowState) -> None:
        self._state = state
        self._rows: list[tuple[Any, ...]] = []

    async def execute(self, query: str, params: Any = None) -> None:
        norm = " ".join(query.split()).upper()
        if "FROM PG_EXTENSION" in norm:
            self._rows = [("0.7.4",)]
        elif "FROM PG_ATTRIBUTE" in norm:
            self._rows = [(f"vector({EMBEDDING_DIM})",)]
        elif "FROM REPOSITORIES WHERE ID = %S" in norm:
            repo_id = params[0]
            repo = self._state.repositories.get(repo_id)
            if repo is None:
                self._rows = []
            else:
                self._rows = [(repo["status"], repo.get("error_message"))]
        else:
            self._rows = []

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeRepoConnection:
    def __init__(self, state: _RepoRowState) -> None:
        self._state = state

    def cursor(self) -> _FakeRepoCursor:
        return _FakeRepoCursor(self._state)


class _FakeRepoPool:
    def __init__(self, state: _RepoRowState) -> None:
        self._state = state

    @asynccontextmanager
    async def connection(self):
        yield _FakeRepoConnection(self._state)


class _FakeRepoDatabase:
    def __init__(self) -> None:
        self.state = _RepoRowState()
        self.pool = _FakeRepoPool(self.state)

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def init_schema(self, embedding_dim: int) -> None:
        return None

    async def verify_embedding_dimension(self, active_dim: int) -> None:
        return None


def test_verify_grounding_flags_fabricated_citation():
    chunks = [_sample_chunk()]
    res = verify_grounding(
        "Token checks run in `verify` [app/missing.py:L1-L5].", chunks
    )
    assert isinstance(res, HallucinationCheck)
    assert res.judge_mode == "deterministic"
    assert res.fabricated_citations == ["app/missing.py:L1-L5"]
    assert res.hallucination_rate > 0.0
    assert res.unsupported_claims >= 1


def test_verify_grounding_passes_supported_answer():
    chunks = [_sample_chunk()]
    res = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L10-L20].", chunks
    )
    assert res.judge_mode == "deterministic"
    assert res.fabricated_citations == []
    assert res.total_claims == 1
    assert res.unsupported_claims == 0
    assert res.hallucination_rate == 0.0


def test_verify_grounding_single_line_and_non_overlapping_citations():
    chunks = [_sample_chunk(start_line=10, end_line=20)]

    ok = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L15].", chunks
    )
    assert ok.fabricated_citations == []
    assert ok.hallucination_rate == 0.0

    out_of_range = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L25].", chunks
    )
    assert out_of_range.fabricated_citations == ["app/auth.py:L25"]
    assert out_of_range.hallucination_rate > 0.0

    bad_span = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L1-L5].", chunks
    )
    assert bad_span.fabricated_citations == ["app/auth.py:L1-L5"]
    assert bad_span.hallucination_rate > 0.0

    inverted = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L20-L10].", chunks
    )
    assert inverted.fabricated_citations == ["app/auth.py:L20-L10"]
    assert inverted.hallucination_rate > 0.0


def test_verify_grounding_flags_unsupported_claim_with_valid_citation():
    chunks = [_sample_chunk()]
    res = verify_grounding(
        "The `verify` function connects to Redis on port 6379 [app/auth.py:L10-L20].",
        chunks,
    )
    assert res.fabricated_citations == []
    assert res.total_claims == 1
    assert res.unsupported_claims == 1
    assert res.hallucination_rate == 1.0


def test_verify_grounding_mixed_claims_headers_abstention_and_bare_citation():
    chunks = [
        _sample_chunk(),
        _sample_chunk(
            chunk_id="c2",
            file_path="app/db.py",
            start_line=1,
            end_line=12,
            symbol_name="connect_pg",
            content="def connect_pg(dsn): return pool.open(dsn)",
        ),
    ]
    answer = (
        "## Overview\n\n"
        "- `verify` handles `token` checks [app/auth.py:L10-L20].\n"
        "- `connect_pg` sends telemetry to Kafka on port 9092 [app/db.py:L1-L12].\n"
    )
    res = verify_grounding(answer, chunks)
    assert res.fabricated_citations == []
    assert res.total_claims == 2
    assert res.unsupported_claims == 1
    assert math.isclose(res.hallucination_rate, 0.5)

    abstention = verify_grounding(
        "No relevant context chunks were retrieved to answer this question.", []
    )
    assert abstention.fabricated_citations == []
    assert abstention.unsupported_claims == 0
    assert abstention.hallucination_rate == 0.0

    bare_fab = verify_grounding("[app/ghost.py:L1-L3]", chunks)
    assert bare_fab.fabricated_citations == ["app/ghost.py:L1-L3"]
    assert bare_fab.hallucination_rate > 0.0

    empty_chunks_claim = verify_grounding("The server listens on port 9999.", [])
    assert empty_chunks_claim.total_claims == 1
    assert empty_chunks_claim.unsupported_claims == 1
    assert empty_chunks_claim.hallucination_rate == 1.0


def test_verify_grounding_skips_fenced_code_blocks():
    chunks = [_sample_chunk()]
    answer = (
        "The `verify` function validates `token` [app/auth.py:L10-L20].\n\n"
        "```python\n"
        "# Example usage\n"
        "result = verify(user_token)\n"
        "print(result)\n"
        "```\n\n"
        "~~~\n"
        "another_example()\n"
        "~~~\n"
    )
    res = verify_grounding(answer, chunks)
    assert res.fabricated_citations == []
    assert res.total_claims == 1
    assert res.unsupported_claims == 0
    assert res.hallucination_rate == 0.0

    fenced_fab = (
        "The `verify` function validates `token` [app/auth.py:L10-L20].\n"
        "```python\n"
        "# See [app/missing.py:L1-L5]\n"
        "```\n"
    )
    fab_res = verify_grounding(fenced_fab, chunks)
    assert fab_res.fabricated_citations == ["app/missing.py:L1-L5"]
    assert fab_res.hallucination_rate > 0.0


def test_verify_grounding_flags_fabricated_backticked_symbols_and_short_tokens():
    chunks = [
        _sample_chunk(
            content="def verify(token): return 'valid' if token else 'none' # support 100",
        )
    ]

    # Fabricated backticked symbol even with high prose overlap and valid citation
    fake_sym = verify_grounding(
        "The `fake_symbol` validates `token` in `verify` [app/auth.py:L10-L20].",
        chunks,
    )
    assert fake_sym.fabricated_citations == []
    assert fake_sym.total_claims == 1
    assert fake_sym.unsupported_claims == 1
    assert fake_sym.hallucination_rate == 1.0

    # Prefix-sharing fabricated symbol (`verify_user` vs `verify`) must not pass
    prefix_sym = verify_grounding(
        "The `verify_user` function checks `token` [app/auth.py:L10-L20].",
        chunks,
    )
    assert prefix_sym.unsupported_claims == 1
    assert prefix_sym.hallucination_rate == 1.0

    # Dotted fabricated attribute must not pass
    dotted_sym = verify_grounding(
        "Calls `verify.missing_attr` with `token` [app/auth.py:L10-L20].",
        chunks,
    )
    assert dotted_sym.unsupported_claims == 1
    assert dotted_sym.hallucination_rate == 1.0

    # Short tokens ('id', 'no', 'up', '1') must not substring-match ('valid', 'none', 'support', '100')
    short_tokens = verify_grounding(
        "Uses id no up 1 [app/auth.py:L10-L20].",
        chunks,
    )
    assert short_tokens.total_claims == 1
    assert short_tokens.unsupported_claims == 1
    assert short_tokens.hallucination_rate == 1.0


def test_verify_grounding_llm_judge_mode_and_fallback():
    chunks = [_sample_chunk()]
    judge = _StubLLMProvider(
        response=json.dumps({"verdicts": ["SUPPORTED", "UNSUPPORTED"]})
    )
    answer = (
        "- `verify` returns True [app/auth.py:L10-L20].\n"
        "- `verify` writes audit logs to S3 [app/auth.py:L10-L20].\n"
    )
    res = verify_grounding(answer, chunks, judge_mode="llm", llm_provider=judge)
    assert res.judge_mode == "llm"
    assert res.total_claims == 2
    assert res.unsupported_claims == 1
    assert math.isclose(res.hallucination_rate, 0.5)
    assert len(judge.calls) == 1

    # Fabricated citation still forces claim to unsupported even if LLM says SUPPORTED.
    permissive_judge = _StubLLMProvider(response=json.dumps({"verdicts": ["SUPPORTED"]}))
    fab_res = verify_grounding(
        "The `verify` function validates `token` [app/fake.py:L1-L2].",
        chunks,
        judge_mode="llm",
        llm_provider=permissive_judge,
    )
    assert fab_res.fabricated_citations == ["app/fake.py:L1-L2"]
    assert fab_res.unsupported_claims == 1
    assert fab_res.hallucination_rate == 1.0

    # Extractive or None provider falls back cleanly to deterministic mode.
    fallback_none = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L10-L20].",
        chunks,
        judge_mode="llm",
        llm_provider=None,
    )
    assert fallback_none.judge_mode == "deterministic"
    assert fallback_none.hallucination_rate == 0.0

    fallback_extractive = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L10-L20].",
        chunks,
        judge_mode="llm",
        llm_provider=ExtractiveGroundedLLMProvider(),
    )
    assert fallback_extractive.judge_mode == "deterministic"
    assert fallback_extractive.hallucination_rate == 0.0

    # Malformed judge output or provider error falls back cleanly to deterministic mode.
    bad_json_judge = _StubLLMProvider(response="not valid json")
    fallback_bad_json = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L10-L20].",
        chunks,
        judge_mode="llm",
        llm_provider=bad_json_judge,
    )
    assert fallback_bad_json.judge_mode == "deterministic"
    assert fallback_bad_json.hallucination_rate == 0.0

    class _ErrorLLMProvider(LLMProvider):
        @property
        def name(self) -> str:
            return "error-llm"

        def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
            raise RuntimeError("upstream timeout")

    fallback_error = verify_grounding(
        "The `verify` function validates `token` [app/auth.py:L10-L20].",
        chunks,
        judge_mode="llm",
        llm_provider=_ErrorLLMProvider(),
    )
    assert fallback_error.judge_mode == "deterministic"
    assert fallback_error.hallucination_rate == 0.0

    # Empty claims (e.g., abstention or blank answer) skip LLM judge call and report deterministic.
    unused_judge = _StubLLMProvider(response=json.dumps({"verdicts": []}))
    empty_claims_res = verify_grounding(
        "No relevant context chunks were retrieved to answer this question.",
        chunks,
        judge_mode="llm",
        llm_provider=unused_judge,
    )
    assert empty_claims_res.judge_mode == "deterministic"
    assert empty_claims_res.total_claims == 0
    assert empty_claims_res.hallucination_rate == 0.0
    assert unused_judge.calls == []

    with pytest.raises(ValueError, match="judge_mode"):
        verify_grounding("ok", chunks, judge_mode="invalid")  # type: ignore[arg-type]


async def test_query_endpoint_validation_and_repo_status_guards():
    db = _FakeRepoDatabase()
    pending_id = uuid4()
    indexing_id = uuid4()
    failed_id = uuid4()
    ready_id = uuid4()
    db.state.repositories[pending_id] = {"status": "pending"}
    db.state.repositories[indexing_id] = {"status": "indexing"}
    db.state.repositories[failed_id] = {"status": "failed", "error_message": "boom"}
    db.state.repositories[ready_id] = {"status": "ready"}

    retriever = _StubRetriever(chunks=[_sample_chunk(repo_id=str(ready_id))])
    llm = _StubLLMProvider("The `verify` function validates `token` [app/auth.py:L10-L20].")
    app = create_app(
        settings=Settings(_env_file=None, embedding_dim=EMBEDDING_DIM),
        db=db,  # type: ignore[arg-type]
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=llm,
        retriever=retriever,  # type: ignore[arg-type]
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        missing_resp = await client.post(
            "/api/query",
            json={"repo_id": str(uuid4()), "query": "How does verify work?"},
        )
        assert missing_resp.status_code == 404

        for bad_id in (pending_id, indexing_id, failed_id):
            conflict_resp = await client.post(
                "/api/query",
                json={"repo_id": str(bad_id), "query": "How does verify work?"},
            )
            assert conflict_resp.status_code == 409

        for invalid_payload in (
            {"repo_id": str(ready_id), "query": "   "},
            {"repo_id": str(ready_id), "query": "valid", "top_k": 0},
            {"repo_id": str(ready_id), "query": "valid", "top_k": 51},
            {"repo_id": str(ready_id), "query": "valid", "top_k": True},
            {"repo_id": str(ready_id), "query": "valid", "chunk_size": 0},
            {"repo_id": str(ready_id), "query": "valid", "rrf_k": -1},
            {"repo_id": str(ready_id), "query": "valid", "strategy": "invalid"},
            {"repo_id": str(ready_id), "query": "valid", "judge_mode": "invalid"},
        ):
            bad_resp = await client.post("/api/query", json=invalid_payload)
            assert bad_resp.status_code == 422


async def test_query_endpoint_offloads_llm_and_returns_diagnostics():
    db = _FakeRepoDatabase()
    ready_id = uuid4()
    db.state.repositories[ready_id] = {"status": "ready"}

    chunk = _sample_chunk(repo_id=str(ready_id))
    retriever = _StubRetriever(chunks=[chunk], latency_ms=7.5)
    llm = _StubLLMProvider(
        "The `verify` function validates `token` [app/auth.py:L10-L20].\n"
        "Also touches [app/invented.py:L99-L105]."
    )
    app = create_app(
        settings=Settings(_env_file=None, embedding_dim=EMBEDDING_DIM),
        db=db,  # type: ignore[arg-type]
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=llm,
        retriever=retriever,  # type: ignore[arg-type]
    )

    event_loop_thread_id = threading.get_ident()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        resp = await client.post(
            "/api/query",
            json={
                "repo_id": str(ready_id),
                "query": "  How does verify work?  ",
                "strategy": "hybrid_rrf",
                "top_k": 3,
                "chunk_size": 512,
                "rrf_k": 40,
            },
        )
        assert resp.status_code == 200
        data = resp.json()

    assert retriever.calls == [
        {
            "repo_id": ready_id,
            "query": "How does verify work?",
            "strategy": "hybrid_rrf",
            "top_k": 3,
            "chunk_size": 512,
            "rrf_k": 40,
        }
    ]
    assert len(llm.calls) == 1
    assert llm.calls[0][2] != event_loop_thread_id

    assert data["retrieval_ms"] == 7.5
    assert data["generation_ms"] >= 0.0
    assert data["total_ms"] >= data["generation_ms"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["chunk_id"] == "c1"
    assert data["citations"][0]["rrf_score"] == 0.03
    assert data["hallucination_check"]["fabricated_citations"] == ["app/invented.py:L99-L105"]
    assert data["hallucination_check"]["hallucination_rate"] > 0.0


async def test_create_app_lifespan_wires_default_retriever():
    db = _FakeRepoDatabase()
    app = create_app(
        settings=Settings(_env_file=None, embedding_dim=EMBEDDING_DIM),
        db=db,  # type: ignore[arg-type]
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=ExtractiveGroundedLLMProvider(),
    )
    async with app.router.lifespan_context(app):
        assert isinstance(app.state.retriever, HybridRetriever)


@pytest.fixture
async def pg_db():
    if not _can_connect_postgres():
        pytest.skip(f"PostgreSQL unavailable at {TEST_DATABASE_URL}")
    db = Database(TEST_DATABASE_URL, min_size=1, max_size=4)
    await db.open()
    try:
        await db.init_schema(EMBEDDING_DIM)
        await db.verify_embedding_dimension(EMBEDDING_DIM)
        yield db
    finally:
        await db.close()


async def test_pg_query_endpoint_full_flow(pg_db: Database):
    repo_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    content = (
        "def verify_jwt_signature(token: str) -> bool:\n"
        "    # Verifies JWT signature and expiration timestamp.\n"
        "    return decode_jwt(token) is not None"
    )
    vec = _unit_vec({0: 1.0})

    async with pg_db.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO repositories (
                id, name, source_type, source_uri, embedding_model, embedding_dim,
                status, file_count, chunk_count
            )
            VALUES (%s, %s, %s, %s, %s, %s, 'ready', 1, 1)
            """,
            (repo_id, "pg-query-test", "local", "/repos/test", "stub", EMBEDDING_DIM),
        )
        await cur.execute(
            """
            INSERT INTO documents (id, repo_id, file_path, language, content_hash, raw_content, line_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (doc_id, repo_id, "app/jwt.py", "python", "h1", content, 3),
        )
        await cur.execute(
            """
            INSERT INTO chunks (
                id, repo_id, document_id, file_path, chunk_index, chunk_size_config,
                start_line, end_line, symbol_name, content, token_count, embedding
            )
            VALUES (%s, %s, %s, %s, 0, 512, 1, 3, %s, %s, 20, %s::vector)
            """,
            (
                chunk_id,
                repo_id,
                doc_id,
                "app/jwt.py",
                "verify_jwt_signature",
                content,
                _vector_literal(vec),
            ),
        )
        await cur.execute(
            """
            INSERT INTO corpus_stats (repo_id, chunk_size_config, total_chunks, avg_token_count)
            VALUES (%s, 512, 1, 20.0)
            """,
            (repo_id,),
        )

    app_db = Database(TEST_DATABASE_URL, min_size=1, max_size=4)
    app = create_app(
        settings=Settings(
            _env_file=None,
            database_url=TEST_DATABASE_URL,
            embedding_dim=EMBEDDING_DIM,
            llm_provider="extractive",
        ),
        db=app_db,
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=ExtractiveGroundedLLMProvider(),
    )

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            for strategy in ("hybrid_rrf", "bm25", "vector"):
                resp = await client.post(
                    "/api/query",
                    json={
                        "repo_id": str(repo_id),
                        "query": "How does verify_jwt_signature work?",
                        "strategy": strategy,
                        "top_k": 5,
                        "chunk_size": 512,
                    },
                )
                assert resp.status_code == 200
                payload = resp.json()
                assert "[app/jwt.py:L1-L3]" in payload["answer"]
                assert len(payload["citations"]) == 1
                assert payload["citations"][0]["file_path"] == "app/jwt.py"
                assert payload["hallucination_check"]["fabricated_citations"] == []
                assert payload["hallucination_check"]["hallucination_rate"] == 0.0
    finally:
        async with pg_db.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute("DELETE FROM repositories WHERE id = %s", (repo_id,))
