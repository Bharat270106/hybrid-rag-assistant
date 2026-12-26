import math
import os
from uuid import UUID, uuid4

import psycopg
import pytest

from app.db.pool import Database
from app.providers.base import EmbeddingProvider, RetrievedChunk
from app.retrieval import HybridRetriever, build_or_tsquery_text, compute_rrf
from app.retrieval.sql_queries import BM25_QUERY, VECTOR_QUERY

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")
EMBEDDING_DIM = 384


def _unit_vec(weights: dict[int, float], dim: int = EMBEDDING_DIM) -> list[float]:
    vec = [0.0] * dim
    for idx, val in weights.items():
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    assert norm > 0.0
    return [v / norm for v in vec]


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(repr(v) for v in vec) + "]"


class _FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, query_vector: list[float], dim: int = EMBEDDING_DIM) -> None:
        self._query_vector = query_vector
        self._dim = dim
        self.calls: list[str] = []

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(self._query_vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return list(self._query_vector)


class _ExplodingEmbeddingProvider(EmbeddingProvider):
    @property
    def dimension(self) -> int:
        return EMBEDDING_DIM

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AssertionError("embed_documents should not be called")

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("embed_query should not be called")


class _ExplodingDb:
    @property
    def pool(self):
        raise AssertionError("database pool should not be accessed")


def _can_connect_postgres() -> bool:
    try:
        with psycopg.connect(TEST_DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


def test_build_or_tsquery_text_handles_punctuation_and_empty():
    assert (
        build_or_tsquery_text("How does `verify_token()` work?")
        == "How | does | verify_token | work"
    )
    assert build_or_tsquery_text("??? !!! ---") == ""
    assert build_or_tsquery_text("") == ""
    assert build_or_tsquery_text("   ") == ""
    assert build_or_tsquery_text("___") == ""
    assert build_or_tsquery_text("__init__ auth auth") == "__init__ | auth"
    assert build_or_tsquery_text("_private_fn(x, y)") == "_private_fn | x | y"


def test_rrf_score_formula():
    # Rank 1 in both with k=60 => 2 / 61
    assert math.isclose(compute_rrf(bm25_rank=1, vector_rank=1, rrf_k=60), 2.0 / 61.0)
    assert math.isclose(compute_rrf(bm25_rank=None, vector_rank=2, rrf_k=60), 1.0 / 62.0)
    assert math.isclose(compute_rrf(bm25_rank=3, vector_rank=None, rrf_k=60), 1.0 / 63.0)
    assert compute_rrf(bm25_rank=None, vector_rank=None, rrf_k=60) == 0.0
    assert math.isclose(compute_rrf(bm25_rank=1, vector_rank=2, rrf_k=10), 1.0 / 11.0 + 1.0 / 12.0)


def test_rrf_score_validates_inputs():
    with pytest.raises(ValueError, match="rrf_k"):
        compute_rrf(bm25_rank=1, vector_rank=1, rrf_k=-1)
    with pytest.raises(ValueError, match="bm25_rank"):
        compute_rrf(bm25_rank=0, vector_rank=1, rrf_k=60)
    with pytest.raises(ValueError, match="vector_rank"):
        compute_rrf(bm25_rank=1, vector_rank=-2, rrf_k=60)


async def test_search_validates_arguments():
    retriever = HybridRetriever(db=_ExplodingDb(), embedding_provider=_ExplodingEmbeddingProvider())
    repo_id = uuid4()

    with pytest.raises(ValueError, match="strategy"):
        await retriever.search(repo_id=repo_id, query="test", strategy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top_k"):
        await retriever.search(repo_id=repo_id, query="test", strategy="bm25", top_k=0)
    with pytest.raises(ValueError, match="chunk_size"):
        await retriever.search(repo_id=repo_id, query="test", strategy="bm25", chunk_size=0)
    with pytest.raises(ValueError, match="rrf_k"):
        await retriever.search(repo_id=repo_id, query="test", strategy="hybrid_rrf", rrf_k=-5)
    with pytest.raises(ValueError, match="candidate_limit"):
        await retriever.search(repo_id=repo_id, query="test", strategy="vector", candidate_limit=0)
    with pytest.raises(ValueError, match="top_k"):
        await retriever.search(repo_id=repo_id, query="test", strategy="bm25", top_k=True)  # type: ignore[arg-type]


async def test_search_bm25_punctuation_only_skips_db_and_embedding():
    retriever = HybridRetriever(db=_ExplodingDb(), embedding_provider=_ExplodingEmbeddingProvider())
    chunks, retrieval_ms = await retriever.search(
        repo_id=uuid4(),
        query="??? !!! ---",
        strategy="bm25",
    )
    assert chunks == []
    assert retrieval_ms >= 0.0


async def test_search_rejects_bad_query_embedding():
    bad_dim_provider = _FakeEmbeddingProvider(query_vector=[1.0, 0.0], dim=EMBEDDING_DIM)
    retriever = HybridRetriever(db=_ExplodingDb(), embedding_provider=bad_dim_provider)
    with pytest.raises(RuntimeError, match="dimension"):
        await retriever.search(repo_id=uuid4(), query="auth", strategy="vector")

    nan_vec = [0.0] * EMBEDDING_DIM
    nan_vec[0] = float("nan")
    nan_provider = _FakeEmbeddingProvider(query_vector=nan_vec, dim=EMBEDDING_DIM)
    nan_retriever = HybridRetriever(db=_ExplodingDb(), embedding_provider=nan_provider)
    with pytest.raises(RuntimeError, match="non-finite"):
        await nan_retriever.search(repo_id=uuid4(), query="auth", strategy="hybrid_rrf")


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


async def _create_repo(db: Database, name: str) -> UUID:
    repo_id = uuid4()
    async with db.pool.connection() as conn, conn.transaction():
        await conn.execute(
            """
            INSERT INTO repositories (
                id, name, source_type, source_uri, embedding_model, embedding_dim, status
            ) VALUES (%s, %s, 'local', %s, 'test-model', %s, 'ready')
            """,
            (repo_id, name, f"/repos/{name}", EMBEDDING_DIM),
        )
    return repo_id


async def _delete_repo(db: Database, repo_id: UUID) -> None:
    async with db.pool.connection() as conn, conn.transaction():
        await conn.execute("DELETE FROM repositories WHERE id = %s", (repo_id,))


async def _seed_chunks(
    db: Database,
    repo_id: UUID,
    rows: list[dict],
    *,
    chunk_size_config: int = 512,
    write_corpus_stats: bool = True,
    override_corpus_stats: tuple[int, float] | None = None,
) -> dict[str, str]:
    doc_ids: dict[str, UUID] = {}
    label_to_chunk_id: dict[str, str] = {}
    async with db.pool.connection() as conn, conn.transaction():
        for idx, row in enumerate(rows):
            file_path = row["file_path"]
            if file_path not in doc_ids:
                doc_id = uuid4()
                doc_ids[file_path] = doc_id
                await conn.execute(
                    """
                    INSERT INTO documents (
                        id, repo_id, file_path, language, content_hash, line_count, raw_content
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        doc_id,
                        repo_id,
                        file_path,
                        row.get("language", "python"),
                        f"hash-{repo_id}-{idx}",
                        row["end_line"],
                        row["content"],
                    ),
                )
            chunk_id = uuid4()
            label_to_chunk_id[row["label"]] = str(chunk_id)
            await conn.execute(
                """
                INSERT INTO chunks (
                    id, repo_id, document_id, file_path, chunk_size_config, chunk_index,
                    symbol_name, start_line, end_line, content, token_count, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                (
                    chunk_id,
                    repo_id,
                    doc_ids[file_path],
                    file_path,
                    row.get("chunk_size_config", chunk_size_config),
                    idx,
                    row.get("symbol_name"),
                    row["start_line"],
                    row["end_line"],
                    row["content"],
                    row["token_count"],
                    _vector_literal(row["embedding"]),
                ),
            )
        if write_corpus_stats:
            if override_corpus_stats is not None:
                total_chunks, avg_tokens = override_corpus_stats
            else:
                matching = [
                    r for r in rows if r.get("chunk_size_config", chunk_size_config) == chunk_size_config
                ]
                total_chunks = len(matching)
                avg_tokens = (
                    sum(r["token_count"] for r in matching) / total_chunks
                    if total_chunks > 0
                    else 0.0
                )
            await conn.execute(
                """
                INSERT INTO corpus_stats (repo_id, chunk_size_config, total_chunks, avg_token_count)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (repo_id, chunk_size_config) DO UPDATE SET
                    total_chunks = EXCLUDED.total_chunks,
                    avg_token_count = EXCLUDED.avg_token_count
                """,
                (repo_id, chunk_size_config, total_chunks, avg_tokens),
            )
    return label_to_chunk_id


def _build_fixture_rows() -> list[dict]:
    return [
        {
            "label": "exact_symbol",
            "file_path": "auth/jwt.py",
            "symbol_name": "verify_token",
            "start_line": 10,
            "end_line": 22,
            "content": (
                "def verify_token(raw_token: str) -> dict:\n"
                "    return verify_token_signature(raw_token)"
            ),
            "token_count": 18,
            # Strong lexical AND strong vector match (should win hybrid_rrf)
            "embedding": _unit_vec({0: 0.75, 1: 0.65}),
        },
        {
            "label": "semantic_only",
            "file_path": "docs/security.md",
            "symbol_name": "session_validation",
            "start_line": 1,
            "end_line": 12,
            "content": (
                "Incoming bearer credentials are cryptographically checked against "
                "rotating signing keys before authorizing requests."
            ),
            "token_count": 20,
            # Best pure cosine match to query vector {0: 1.0}
            "embedding": _unit_vec({0: 0.99, 1: 0.14}),
        },
        {
            "label": "partial_mention",
            "file_path": "api/middleware.py",
            "symbol_name": "auth_middleware",
            "start_line": 5,
            "end_line": 25,
            "content": (
                "def auth_middleware(request):\n"
                "    # Calls verify_token once per inbound request header.\n"
                "    return handler(request)"
            ),
            "token_count": 45,
            # Weak vector similarity
            "embedding": _unit_vec({0: 0.2, 2: 0.98}),
        },
        {
            "label": "unrelated",
            "file_path": "utils/colors.py",
            "symbol_name": "hex_to_rgb",
            "start_line": 1,
            "end_line": 8,
            "content": "def hex_to_rgb(hex_code: str) -> tuple[int, int, int]: return (0, 0, 0)",
            "token_count": 15,
            "embedding": _unit_vec({3: 1.0}),
        },
        {
            "label": "other_chunk_size",
            "file_path": "auth/legacy.py",
            "symbol_name": "verify_token",
            "start_line": 1,
            "end_line": 4,
            "content": "def verify_token(): verify_token(); verify_token(); verify_token()",
            "token_count": 10,
            "chunk_size_config": 256,
            "embedding": _unit_vec({0: 1.0}),
        },
    ]


async def test_pg_bm25_vector_and_hybrid_rrf_retrieval(pg_db: Database):
    repo_id = await _create_repo(pg_db, "retrieval-main")
    other_repo_id = await _create_repo(pg_db, "retrieval-other")
    try:
        ids = await _seed_chunks(pg_db, repo_id, _build_fixture_rows())
        await _seed_chunks(
            pg_db,
            other_repo_id,
            [
                {
                    "label": "other_repo_exact",
                    "file_path": "auth/other.py",
                    "symbol_name": "verify_token",
                    "start_line": 1,
                    "end_line": 5,
                    "content": "def verify_token(): verify_token(); verify_token(); verify_token()",
                    "token_count": 8,
                    "embedding": _unit_vec({0: 1.0}),
                }
            ],
        )

        query_vec = _unit_vec({0: 1.0})
        provider = _FakeEmbeddingProvider(query_vector=query_vec)
        retriever = HybridRetriever(db=pg_db, embedding_provider=provider)

        # 1. BM25 ranks exact symbol match first and respects repo_id + chunk_size filters.
        bm25_chunks, bm25_ms = await retriever.search(
            repo_id=repo_id,
            query="verify_token",
            strategy="bm25",
            top_k=5,
            chunk_size=512,
        )
        assert bm25_ms >= 0.0
        assert provider.calls == []
        assert all(isinstance(c, RetrievedChunk) for c in bm25_chunks)
        bm25_ids = [c.chunk_id for c in bm25_chunks]
        assert bm25_ids == [ids["exact_symbol"], ids["partial_mention"]]
        assert bm25_chunks[0].bm25_rank == 1
        assert bm25_chunks[1].bm25_rank == 2
        assert bm25_chunks[0].bm25_score > bm25_chunks[1].bm25_score > 0.0
        assert bm25_chunks[0].vector_rank is None
        assert bm25_chunks[0].vector_score == 0.0
        assert bm25_chunks[0].rrf_score == 0.0

        # 2. Vector ranks semantic match first.
        vector_chunks, vector_ms = await retriever.search(
            repo_id=repo_id,
            query="how are bearer credentials validated",
            strategy="vector",
            top_k=4,
            chunk_size=512,
        )
        assert vector_ms >= 0.0
        assert [c.chunk_id for c in vector_chunks] == [
            ids["semantic_only"],
            ids["exact_symbol"],
            ids["partial_mention"],
            ids["unrelated"],
        ]
        assert vector_chunks[0].vector_rank == 1
        assert math.isclose(vector_chunks[0].vector_score, 0.99 / math.hypot(0.99, 0.14), rel_tol=1e-5)
        assert vector_chunks[0].bm25_rank is None
        assert vector_chunks[0].bm25_score == 0.0
        assert vector_chunks[0].rrf_score == 0.0

        # 3. Hybrid RRF combines both rankings consistently.
        hybrid_chunks, hybrid_ms = await retriever.search(
            repo_id=repo_id,
            query="verify_token",
            strategy="hybrid_rrf",
            top_k=4,
            chunk_size=512,
            rrf_k=60,
        )
        assert hybrid_ms >= 0.0
        assert len(hybrid_chunks) == 4
        # exact_symbol is BM25 rank 1 + vector rank 2 => 1/61 + 1/62 (beats semantic_only 1/61)
        assert hybrid_chunks[0].chunk_id == ids["exact_symbol"]
        assert hybrid_chunks[0].bm25_rank == 1
        assert hybrid_chunks[0].vector_rank == 2
        assert math.isclose(
            hybrid_chunks[0].rrf_score,
            compute_rrf(bm25_rank=1, vector_rank=2, rrf_k=60),
            rel_tol=1e-9,
        )

        by_id = {c.chunk_id: c for c in hybrid_chunks}
        assert by_id[ids["semantic_only"]].bm25_rank is None
        assert by_id[ids["semantic_only"]].bm25_score == 0.0
        assert by_id[ids["semantic_only"]].vector_rank == 1
        assert math.isclose(
            by_id[ids["semantic_only"]].rrf_score,
            compute_rrf(bm25_rank=None, vector_rank=1, rrf_k=60),
            rel_tol=1e-9,
        )

        bm25_by_id = {c.chunk_id: c for c in bm25_chunks}
        vector_by_id = {c.chunk_id: c for c in vector_chunks}
        for chunk in hybrid_chunks:
            assert math.isclose(
                chunk.rrf_score,
                compute_rrf(chunk.bm25_rank, chunk.vector_rank, rrf_k=60),
                rel_tol=1e-9,
            )
            if chunk.chunk_id in bm25_by_id:
                assert chunk.bm25_rank == bm25_by_id[chunk.chunk_id].bm25_rank
                assert math.isclose(
                    chunk.bm25_score, bm25_by_id[chunk.chunk_id].bm25_score, rel_tol=1e-9
                )
            if chunk.chunk_id in vector_by_id:
                assert chunk.vector_rank == vector_by_id[chunk.chunk_id].vector_rank
                assert math.isclose(
                    chunk.vector_score, vector_by_id[chunk.chunk_id].vector_score, rel_tol=1e-9
                )

        # 4. Punctuation-only query with hybrid_rrf returns vector results without SQL error.
        punct_chunks, punct_ms = await retriever.search(
            repo_id=repo_id,
            query="???",
            strategy="hybrid_rrf",
            top_k=3,
            chunk_size=512,
            rrf_k=60,
        )
        assert punct_ms >= 0.0
        assert [c.chunk_id for c in punct_chunks] == [
            ids["semantic_only"],
            ids["exact_symbol"],
            ids["partial_mention"],
        ]
        for rank, chunk in enumerate(punct_chunks, start=1):
            assert chunk.bm25_rank is None
            assert chunk.bm25_score == 0.0
            assert chunk.vector_rank == rank
            assert math.isclose(
                chunk.rrf_score,
                compute_rrf(bm25_rank=None, vector_rank=rank, rrf_k=60),
                rel_tol=1e-9,
            )

        # 5. Stopword-only query returns [] for bm25 and vector results for hybrid_rrf.
        stop_bm25, _ = await retriever.search(
            repo_id=repo_id,
            query="the and or",
            strategy="bm25",
            top_k=3,
            chunk_size=512,
        )
        assert stop_bm25 == []

        stop_hybrid, _ = await retriever.search(
            repo_id=repo_id,
            query="the and or",
            strategy="hybrid_rrf",
            top_k=3,
            chunk_size=512,
            rrf_k=60,
        )
        assert [c.chunk_id for c in stop_hybrid] == [
            ids["semantic_only"],
            ids["exact_symbol"],
            ids["partial_mention"],
        ]
        assert all(c.bm25_rank is None and c.bm25_score == 0.0 for c in stop_hybrid)
    finally:
        await _delete_repo(pg_db, repo_id)
        await _delete_repo(pg_db, other_repo_id)


async def test_pg_empty_repo_and_zero_or_missing_corpus_stats(pg_db: Database):
    missing_stats_repo = await _create_repo(pg_db, "empty-missing-stats")
    zero_stats_repo = await _create_repo(pg_db, "empty-zero-stats")
    zero_stats_with_chunk_repo = await _create_repo(pg_db, "chunk-zero-stats")
    try:
        await _seed_chunks(
            pg_db,
            zero_stats_repo,
            [],
            write_corpus_stats=True,
            override_corpus_stats=(0, 0.0),
        )
        await _seed_chunks(
            pg_db,
            zero_stats_with_chunk_repo,
            [
                {
                    "label": "solo",
                    "file_path": "solo.py",
                    "symbol_name": "verify_token",
                    "start_line": 1,
                    "end_line": 3,
                    "content": "def verify_token(): return True",
                    "token_count": 0,
                    "embedding": _unit_vec({0: 1.0}),
                }
            ],
            write_corpus_stats=True,
            override_corpus_stats=(0, 0.0),
        )

        retriever = HybridRetriever(
            db=pg_db,
            embedding_provider=_FakeEmbeddingProvider(query_vector=_unit_vec({0: 1.0})),
        )

        for repo_id in (missing_stats_repo, zero_stats_repo):
            for strategy in ("bm25", "vector", "hybrid_rrf"):
                chunks, ms = await retriever.search(
                    repo_id=repo_id,
                    query="verify_token",
                    strategy=strategy,  # type: ignore[arg-type]
                )
                assert chunks == []
                assert ms >= 0.0

        # Zero corpus_stats with an existing chunk must never divide by zero.
        chunks, _ = await retriever.search(
            repo_id=zero_stats_with_chunk_repo,
            query="verify_token",
            strategy="bm25",
        )
        assert len(chunks) == 1
        assert math.isfinite(chunks[0].bm25_score)
        assert chunks[0].bm25_score >= 0.0
    finally:
        await _delete_repo(pg_db, missing_stats_repo)
        await _delete_repo(pg_db, zero_stats_repo)
        await _delete_repo(pg_db, zero_stats_with_chunk_repo)


async def test_pg_queries_compatible_with_gin_and_hnsw_indexes(pg_db: Database):
    repo_id = await _create_repo(pg_db, "explain-repo")
    try:
        rows = [
            {
                "label": f"c{i}",
                "file_path": f"mod/f{i}.py",
                "symbol_name": "verify_token" if i == 0 else f"helper_{i}",
                "start_line": 1,
                "end_line": 4,
                "content": f"def helper_{i}(): return {i}",
                "token_count": 8,
                "embedding": _unit_vec({i % EMBEDDING_DIM: 1.0}),
            }
            for i in range(100)
        ]
        await _seed_chunks(pg_db, repo_id, rows)
        vec_lit = _vector_literal(_unit_vec({0: 1.0}))

        async with pg_db.pool.connection() as conn, conn.transaction():
            await conn.execute("ANALYZE chunks")
            await conn.execute("SET LOCAL enable_seqscan = off")
            async with conn.cursor() as cur:
                await cur.execute(
                    f"EXPLAIN {BM25_QUERY}",
                    {
                        "repo_id": repo_id,
                        "chunk_size": 512,
                        "tsquery_text": "verify_token",
                        "query_terms_text": "verify_token",
                        "bm25_k1": 1.5,
                        "bm25_b": 0.75,
                        "candidate_limit": 50,
                        "top_k": 5,
                    },
                )
                bm25_plan = "\n".join(row[0] for row in await cur.fetchall())
                assert "idx_chunks_tsv_gin" in bm25_plan

                await conn.execute("SET LOCAL enable_bitmapscan = off")
                await conn.execute("SET LOCAL enable_sort = off")
                await cur.execute(
                    f"EXPLAIN {VECTOR_QUERY}",
                    {
                        "repo_id": repo_id,
                        "chunk_size": 512,
                        "query_vec": vec_lit,
                        "candidate_limit": 5,
                        "top_k": 5,
                    },
                )
                vector_plan = "\n".join(row[0] for row in await cur.fetchall())
                assert "idx_chunks_embedding_hnsw" in vector_plan
    finally:
        await _delete_repo(pg_db, repo_id)


async def test_pg_rare_exact_symbol_not_evicted_by_common_term_decoys(pg_db: Database):
    repo_id = await _create_repo(pg_db, "rare-symbol-regression")
    try:
        decoy_rows = [
            {
                "label": f"decoy_{i}",
                "file_path": f"handlers/h{i}.py",
                "symbol_name": f"handle_error_{i}",
                "start_line": 1,
                "end_line": 5,
                "content": (
                    f"def handle_error_{i}():\n"
                    "    error error error error config config config config"
                ),
                "token_count": 20,
                "embedding": _unit_vec({5: 1.0}),
            }
            for i in range(220)
        ]
        rows = decoy_rows + [
            {
                "label": "exact_symbol",
                "file_path": "auth/tokens.py",
                "symbol_name": "verify_token",
                "start_line": 1,
                "end_line": 4,
                "content": "def verify_token(raw_token: str) -> bool: return bool(raw_token)",
                "token_count": 12,
                # Ranks #2 in vector (behind unrelated_vec at #1) so BM25 rank #1 decides RRF #1.
                "embedding": _unit_vec({0: 0.2, 6: 0.98}),
            },
            {
                "label": "unrelated_vec",
                "file_path": "docs/overview.md",
                "symbol_name": "overview",
                "start_line": 1,
                "end_line": 3,
                "content": "Architectural notes covering deployment topology and monitoring.",
                "token_count": 10,
                "embedding": _unit_vec({0: 0.9, 1: 0.43}),
            },
        ]
        ids = await _seed_chunks(pg_db, repo_id, rows)

        retriever = HybridRetriever(
            db=pg_db,
            embedding_provider=_FakeEmbeddingProvider(query_vector=_unit_vec({0: 1.0})),
        )
        query = "How does verify_token handle error config?"

        bm25_chunks, _ = await retriever.search(
            repo_id=repo_id,
            query=query,
            strategy="bm25",
            top_k=5,
            chunk_size=512,
        )
        assert len(bm25_chunks) == 5
        assert bm25_chunks[0].chunk_id == ids["exact_symbol"]
        assert bm25_chunks[0].bm25_rank == 1
        assert bm25_chunks[0].bm25_score > bm25_chunks[1].bm25_score

        hybrid_chunks, _ = await retriever.search(
            repo_id=repo_id,
            query=query,
            strategy="hybrid_rrf",
            top_k=5,
            chunk_size=512,
            rrf_k=60,
        )
        assert len(hybrid_chunks) == 5
        assert hybrid_chunks[0].chunk_id == ids["exact_symbol"]
        assert hybrid_chunks[0].bm25_rank == 1
        assert hybrid_chunks[0].vector_rank == 2
        assert math.isclose(
            hybrid_chunks[0].rrf_score,
            compute_rrf(bm25_rank=1, vector_rank=2, rrf_k=60),
            rel_tol=1e-9,
        )
    finally:
        await _delete_repo(pg_db, repo_id)
