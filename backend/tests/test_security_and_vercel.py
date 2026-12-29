"""Tests for production security hardening, admin API key auth, and Vercel serverless adaptations."""

import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from app.core.config import Settings
from app.ingestion.loader import download_github_zipball
from app.main import create_app
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.embeddings import FastEmbedProvider


class _StubEmbeddingProvider(EmbeddingProvider):
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0] * 384


class _StubLLMProvider(LLMProvider):
    name = "stub"

    def generate(self, prompt: str, context: list) -> str:
        return "Stub answer [src/app.py:1-5]"


def _build_mock_db(*, query_row=None, eval_rows=None, fetchall_rows=None):
    class _Cursor:
        def __init__(self) -> None:
            self._sql = ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def execute(self, sql, params=None):
            self._sql = str(sql)

        async def fetchone(self):
            if "pg_extension" in self._sql:
                return ("0.8.0",)
            return query_row

        async def fetchall(self):
            if eval_rows is not None and "eval_runs" in self._sql:
                return eval_rows
            return fetchall_rows or []

    class _Tx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _Conn:
        def cursor(self):
            return _Cursor()

        def transaction(self):
            return _Tx()

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _Pool:
        def connection(self):
            return _Conn()

    class _MockDb:
        def __init__(self) -> None:
            self.pool = _Pool()

        async def open(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def init_schema(self, dim: int) -> None:
            return None

        async def verify_embedding_dimension(self, dim: int) -> None:
            return None

    return _MockDb()


def test_settings_applies_vercel_defaults(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("ADMIN_API_KEY", "  secret-key  ")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", " https://app.example.com/ , *, https://docs.example.com ")

    settings = Settings(_env_file=None)
    assert settings.is_vercel is True
    assert settings.disable_local_ingestion is True
    assert settings.run_jobs_inline is True
    assert settings.fastembed_cache_path == "/tmp/fastembed_cache"
    assert settings.max_upload_bytes == 4_000_000
    assert settings.admin_api_key == "secret-key"
    assert settings.get_cors_origins() == [
        "https://app.example.com",
        "https://docs.example.com",
    ]


def test_fastembed_provider_passes_cache_dir(monkeypatch, tmp_path: Path):
    import os

    for key in (
        "FASTEMBED_CACHE_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_XET_CACHE",
        "XDG_CACHE_HOME",
        "HF_HUB_DISABLE_XET",
    ):
        monkeypatch.delenv(key, raising=False)

    recorded: dict[str, object] = {}

    class _FakeTextEmbedding:
        def __init__(self, **kwargs):
            recorded.update(kwargs)

        def embed(self, texts):
            return [[0.1, 0.2] for _ in texts]

    monkeypatch.setitem(
        __import__("sys").modules,
        "fastembed",
        SimpleNamespace(TextEmbedding=_FakeTextEmbedding),
    )

    cache_path = str(tmp_path / "custom-fastembed")
    provider = FastEmbedProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimension=384,
        cache_dir=cache_path,
    )
    vectors = provider.embed_documents(["hello"])
    assert len(vectors) == 1
    assert recorded == {
        "model_name": "BAAI/bge-small-en-v1.5",
        "cache_dir": cache_path,
    }
    assert os.environ["HF_HOME"] == str(Path(cache_path) / "hf")
    assert os.environ["HF_HUB_DISABLE_XET"] == "1"


def _make_zip_bytes(entries: dict[str, bytes], *, comment: bytes = b"") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.comment = comment
        for path, content in entries.items():
            zf.writestr(path, content)
    return buf.getvalue()


def test_download_github_zipball_follows_github_redirect_and_strips_wrapper(tmp_path: Path):
    sha = "a" * 40
    zip_bytes = _make_zip_bytes(
        {
            f"octocat-hello-{sha[:7]}/README.md": b"# Hello\n",
            f"octocat-hello-{sha[:7]}/src/main.py": b"print('hi')\n",
        },
        comment=sha.encode("ascii"),
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.github.com":
            return httpx.Response(
                302,
                headers={"Location": "https://codeload.github.com/octocat/hello/legacy.zip/main"},
            )
        if request.url.host == "codeload.github.com":
            return httpx.Response(200, content=zip_bytes)
        raise AssertionError(f"Unexpected host: {request.url.host}")

    commit_sha = download_github_zipball(
        "https://github.com/octocat/hello",
        "main",
        tmp_path,
        transport=httpx.MockTransport(_handler),
    )

    assert commit_sha == sha
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "# Hello\n"
    assert (tmp_path / "src" / "main.py").read_text(encoding="utf-8") == "print('hi')\n"


def test_download_github_zipball_blocks_non_github_redirect(tmp_path: Path):
    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302,
            headers={"Location": "https://evil.example.com/payload.zip"},
        )

    with pytest.raises(RuntimeError, match="Refused non-GitHub redirect"):
        download_github_zipball(
            "https://github.com/octocat/hello",
            None,
            tmp_path,
            transport=httpx.MockTransport(_handler),
        )


async def test_admin_key_protects_mutating_routes_only():
    repo_id = uuid4()
    db = _build_mock_db(query_row=("ready", None), fetchall_rows=[])
    ingestion = SimpleNamespace(
        create_repository=AsyncMock(return_value=repo_id),
        run_github_job=AsyncMock(),
        run_directory_job=AsyncMock(),
    )
    retriever = SimpleNamespace(
        search=AsyncMock(return_value=([], 1.2))
    )
    eval_runner = SimpleNamespace(
        dataset_path=Path("eval/eval_dataset.jsonl"),
        create_run_record=AsyncMock(return_value=uuid4()),
        execute_run_job=AsyncMock(),
    )
    settings = Settings(
        _env_file=None,
        admin_api_key="top-secret-key",
        disable_local_ingestion=True,
        run_jobs_inline=True,
    )
    app = create_app(
        settings=settings,
        db=db,
        embedding_provider=_StubEmbeddingProvider(),
        llm_provider=_StubLLMProvider(),
        ingestion_service=ingestion,
        retriever=retriever,
        eval_runner=eval_runner,
    )

    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        # Public endpoints remain accessible without X-API-Key
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["admin_required"] is True
        assert health_data["local_ingestion_enabled"] is False

        repos_resp = await client.get("/api/repos")
        assert repos_resp.status_code == 200

        evals_resp = await client.get("/api/eval/runs")
        assert evals_resp.status_code == 200

        query_resp = await client.post(
            "/api/query",
            json={"repo_id": str(repo_id), "query": "How does auth work?"},
        )
        assert query_resp.status_code == 200

        # Query length cap (2000 chars)
        long_query_resp = await client.post(
            "/api/query",
            json={"repo_id": str(repo_id), "query": "x" * 2001},
        )
        assert long_query_resp.status_code == 422

        # Missing key -> 401
        unauth_ingest = await client.post(
            "/api/repos/ingest",
            json={"source_type": "github", "source_uri": "https://github.com/octocat/hello"},
        )
        assert unauth_ingest.status_code == 401

        unauth_delete = await client.delete(f"/api/repos/{repo_id}")
        assert unauth_delete.status_code == 401

        unauth_eval = await client.post("/api/eval/run", json={})
        assert unauth_eval.status_code == 401

        # Wrong key -> 403
        bad_ingest = await client.post(
            "/api/repos/ingest",
            headers={"X-API-Key": "wrong"},
            json={"source_type": "github", "source_uri": "https://github.com/octocat/hello"},
        )
        assert bad_ingest.status_code == 403

        # Valid key still blocks disabled local ingestion -> 403
        local_blocked = await client.post(
            "/api/repos/ingest",
            headers={"X-API-Key": "top-secret-key"},
            json={"source_type": "local", "source_uri": "/repos/demo"},
        )
        assert local_blocked.status_code == 403

        # Valid key runs GitHub ingestion inline -> 202 and calls run_github_job inline
        ok_ingest = await client.post(
            "/api/repos/ingest",
            headers={"X-API-Key": "top-secret-key"},
            json={"source_type": "github", "source_uri": "https://github.com/octocat/hello"},
        )
        assert ok_ingest.status_code == 202
        assert ok_ingest.json()["status"] == "ready"
        ingestion.run_github_job.assert_awaited_once()

        # Bearer token works for /api/eval/run and awaits execute_run_job inline
        ok_eval = await client.post(
            "/api/eval/run",
            headers={"Authorization": "Bearer top-secret-key"},
            json={"chunk_sizes": [512], "strategies": ["hybrid_rrf"]},
        )
        assert ok_eval.status_code == 202
        eval_runner.execute_run_job.assert_awaited_once()
