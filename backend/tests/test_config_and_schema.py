import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.db.pool import Database, assert_schema_dimension_matches, render_schema_sql
from app.main import create_app


def test_settings_defaults():
    s = Settings(_env_file=None)
    assert s.embedding_provider == "fastembed"
    assert s.embedding_model == "BAAI/bge-small-en-v1.5"
    assert s.embedding_dim == 384
    assert s.llm_provider == "auto"
    assert s.local_repos_root == "/repos"
    assert s.max_upload_bytes == 52428800
    assert s.max_upload_files == 2000
    assert hasattr(s, "database_url")
    assert hasattr(s, "embedding_base_url")
    assert hasattr(s, "embedding_api_key")
    assert hasattr(s, "llm_model")
    assert hasattr(s, "llm_base_url")
    assert hasattr(s, "llm_api_key")
    assert hasattr(s, "gemini_api_key")
    assert get_settings() is not None


def test_settings_normalizes_blank_optional_env_vars_to_none(monkeypatch):
    for key in (
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.setenv(key, "   ")

    s = Settings(_env_file=None)
    assert s.embedding_base_url is None
    assert s.embedding_api_key is None
    assert s.llm_model is None
    assert s.llm_base_url is None
    assert s.llm_api_key is None
    assert s.gemini_api_key is None


def test_settings_rejects_non_positive_embedding_dim():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_dim=-384)


def test_schema_templates_embedding_dim():
    sql = render_schema_sql(embedding_dim=768)
    assert "vector(768)" in sql
    assert "__EMBEDDING_DIM__" not in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS repositories" in sql
    assert "CREATE TABLE IF NOT EXISTS documents" in sql
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql
    assert "CREATE TABLE IF NOT EXISTS corpus_stats" in sql
    assert "CREATE TABLE IF NOT EXISTS eval_runs" in sql
    assert "source_type IN ('github', 'local', 'upload')" in sql
    assert "status IN ('pending', 'running', 'completed', 'failed')" in sql
    assert "idx_chunks_repo_size" in sql
    assert "idx_chunks_tsv_gin" in sql
    assert "idx_chunks_embedding_hnsw" in sql


def test_schema_rejects_non_positive_embedding_dim():
    with pytest.raises(ValueError):
        render_schema_sql(embedding_dim=0)
    with pytest.raises(ValueError):
        render_schema_sql(embedding_dim=-384)


def test_dimension_mismatch_raises_clear_error():
    assert_schema_dimension_matches(db_dim=384, active_dim=384)
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        assert_schema_dimension_matches(db_dim=384, active_dim=1536)


async def test_health_endpoint_reports_ok_with_mocked_db():
    class _FakeCursor:
        async def execute(self, query):
            self._query = query

        async def fetchone(self):
            return ("0.7.4",)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakePool:
        def connection(self):
            return _FakeConn()

    class _FakeDb:
        def __init__(self):
            self.opened = False
            self.closed = False
            self.init_dim = None
            self.verified_dim = None
            self.pool = _FakePool()

        async def open(self):
            self.opened = True

        async def close(self):
            self.closed = True

        async def init_schema(self, embedding_dim: int):
            self.init_dim = embedding_dim

        async def verify_embedding_dimension(self, expected_dim: int):
            self.verified_dim = expected_dim
            return expected_dim

    fake_db = _FakeDb()
    settings = Settings(_env_file=None)
    app = create_app(settings=settings, db=fake_db)

    async with app.router.lifespan_context(app):
        assert fake_db.opened is True
        assert fake_db.init_dim == 384
        assert fake_db.verified_dim == 384

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["database"] == "ok"
            assert body["pgvector"] == "0.7.4"
            assert body["embedding_provider"] == "fastembed"
            assert body["embedding_dim"] == 384
            assert body["llm_provider"] == "extractive"

    assert fake_db.closed is True


async def test_health_endpoint_returns_503_when_pgvector_missing_or_db_errors():
    class _MissingPgvectorCursor:
        async def execute(self, query):
            self._query = query

        async def fetchone(self):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeConn:
        def cursor(self):
            return _MissingPgvectorCursor()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakePool:
        def connection(self):
            return _FakeConn()

    class _FakeDb:
        def __init__(self):
            self.pool = _FakePool()

        async def open(self):
            pass

        async def close(self):
            pass

        async def init_schema(self, embedding_dim: int):
            pass

        async def verify_embedding_dimension(self, expected_dim: int):
            return expected_dim

    app = create_app(settings=Settings(_env_file=None), db=_FakeDb())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["pgvector"] is None

    class _ErrorPool:
        def connection(self):
            raise RuntimeError("db unavailable")

    error_db = _FakeDb()
    error_db.pool = _ErrorPool()
    app_err = create_app(settings=Settings(_env_file=None), db=error_db)
    async with (
        app_err.router.lifespan_context(app_err),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_err), base_url="http://test"
        ) as client,
    ):
        resp = await client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "error"
        assert resp.json()["database"] == "error"
        assert "db unavailable" in resp.json()["detail"]


def test_database_pool_not_open_raises():
    db = Database("postgresql://rag:rag@localhost:5432/rag")
    with pytest.raises(RuntimeError, match="not open"):
        _ = db.pool


async def test_database_init_schema_and_verify_dimension():
    executed_sql: list[str] = []
    tx_entered = False

    class _FakeTx:
        async def __aenter__(self):
            nonlocal tx_entered
            tx_entered = True
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeCursor:
        async def execute(self, query):
            executed_sql.append(query)

        async def fetchone(self):
            return ("vector(384)",)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeConn:
        def transaction(self):
            return _FakeTx()

        def cursor(self):
            return _FakeCursor()

        async def execute(self, sql):
            executed_sql.append(sql)

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakePool:
        def connection(self):
            return _FakeConn()

    db = Database("postgresql://rag:rag@localhost:5432/rag")
    db._pool = _FakePool()

    await db.init_schema(384)
    assert tx_entered is True
    assert any("vector(384)" in sql for sql in executed_sql)

    dim = await db.verify_embedding_dimension(384)
    assert dim == 384

    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        await db.verify_embedding_dimension(1536)
