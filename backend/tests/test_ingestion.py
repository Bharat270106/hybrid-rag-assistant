import asyncio
import hashlib
import io
import stat
import subprocess
import zipfile
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid4

import httpx
import pytest

from app.core.config import Settings
from app.ingestion.loader import (
    LoadedFile,
    UploadTooLargeError,
    clone_github_repo,
    extract_zip_safely,
    load_local_directory,
    resolve_local_repo_path,
    save_uploaded_files_safely,
    validate_github_url,
)
from app.ingestion.service import IngestionService
from app.main import create_app
from app.providers.base import EmbeddingProvider, LLMProvider, RetrievedChunk


class _StubEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dim: int = 4, fail_on_call: int | None = None) -> None:
        self._dim = dim
        self._fail_on_call = fail_on_call
        self.calls: list[list[str]] = []

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._fail_on_call is not None and len(self.calls) == self._fail_on_call:
            raise RuntimeError("embedding backend exploded")
        return [
            [float((idx + 1) % 7) * 0.1] * self._dim for idx, _ in enumerate(texts)
        ]

    def embed_query(self, text: str) -> list[float]:
        return [0.25] * self._dim


class _StubLLMProvider(LLMProvider):
    @property
    def name(self) -> str:
        return "stub"

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        return "ok"


@dataclass
class _InMemoryState:
    repositories: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    documents: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    chunks: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    corpus_stats: dict[tuple[UUID, int], dict[str, Any]] = field(default_factory=dict)
    executed_sql: list[str] = field(default_factory=list)
    fail_on_chunk_insert: bool = False


class _FakeCursor:
    def __init__(self, state: _InMemoryState, tx_active: bool) -> None:
        self._state = state
        self._tx_active = tx_active
        self._rows: list[tuple[Any, ...]] = []

    async def execute(self, query: str, params: Any = None) -> None:
        norm = " ".join(query.split())
        self._state.executed_sql.append(norm)
        self._rows = _apply_sql(self._state, norm, params)

    async def executemany(self, query: str, params_seq: Any) -> None:
        norm = " ".join(query.split())
        self._state.executed_sql.append(norm)
        for params in params_seq:
            _apply_sql(self._state, norm, params)

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


def _apply_sql(
    state: _InMemoryState, norm: str, params: Any
) -> list[tuple[Any, ...]]:
    upper = norm.upper()
    if "FROM PG_EXTENSION" in upper:
        return [("0.7.4",)]
    if "FROM PG_ATTRIBUTE" in upper:
        return [("vector(4)",)]

    if upper.startswith("INSERT INTO REPOSITORIES"):
        if isinstance(params, dict):
            repo_id = params["id"]
            existing = state.repositories.get(repo_id)
            if existing is None:
                state.repositories[repo_id] = {
                    "id": repo_id,
                    "name": params.get("name") or params.get("default_name"),
                    "source_type": params.get("source_type")
                    or params.get("default_source_type", "local"),
                    "source_uri": params.get("source_uri")
                    or params.get("default_source_uri", ""),
                    "branch": params.get("branch"),
                    "commit_sha": params.get("commit_sha"),
                    "embedding_model": params["embedding_model"],
                    "embedding_dim": params["embedding_dim"],
                    "status": params["status"],
                    "error_message": params.get("error_message"),
                    "file_count": params.get("file_count", 0),
                    "chunk_count": params.get("chunk_count", 0),
                    "created_at": "2026-12-26T00:00:00+00:00",
                    "updated_at": "2026-12-26T00:00:00+00:00",
                }
            else:
                if params.get("name") is not None:
                    existing["name"] = params["name"]
                if params.get("source_type") is not None:
                    existing["source_type"] = params["source_type"]
                if params.get("source_uri") is not None:
                    existing["source_uri"] = params["source_uri"]
                if params.get("branch") is not None:
                    existing["branch"] = params["branch"]
                if params.get("commit_sha") is not None:
                    existing["commit_sha"] = params["commit_sha"]
                existing["embedding_model"] = params["embedding_model"]
                existing["embedding_dim"] = params["embedding_dim"]
                existing["status"] = params["status"]
                existing["error_message"] = params.get("error_message")
        else:
            (
                repo_id,
                name,
                source_type,
                source_uri,
                branch,
                commit_sha,
                embedding_model,
                embedding_dim,
                status,
            ) = params
            state.repositories[repo_id] = {
                "id": repo_id,
                "name": name,
                "source_type": source_type,
                "source_uri": source_uri,
                "branch": branch,
                "commit_sha": commit_sha,
                "embedding_model": embedding_model,
                "embedding_dim": embedding_dim,
                "status": status,
                "error_message": None,
                "file_count": 0,
                "chunk_count": 0,
                "created_at": "2026-12-26T00:00:00+00:00",
                "updated_at": "2026-12-26T00:00:00+00:00",
            }
        return []

    if upper.startswith("UPDATE REPOSITORIES SET NAME = COALESCE("):
        repo_id = params["id"]
        existing = state.repositories.get(repo_id)
        if existing is None:
            return []
        if params.get("name") is not None:
            existing["name"] = params["name"]
        if params.get("source_type") is not None:
            existing["source_type"] = params["source_type"]
        if params.get("source_uri") is not None:
            existing["source_uri"] = params["source_uri"]
        if params.get("branch") is not None:
            existing["branch"] = params["branch"]
        if params.get("commit_sha") is not None:
            existing["commit_sha"] = params["commit_sha"]
        existing["embedding_model"] = params["embedding_model"]
        existing["embedding_dim"] = params["embedding_dim"]
        existing["status"] = params["status"]
        existing["error_message"] = None
        return [(repo_id,)]

    if upper.startswith("SELECT ID FROM REPOSITORIES WHERE ID = %S FOR UPDATE"):
        (repo_id,) = params
        return [(repo_id,)] if repo_id in state.repositories else []

    if upper.startswith("UPDATE REPOSITORIES SET STATUS = 'FAILED'"):
        error_message, repo_id = params
        if repo_id in state.repositories:
            state.repositories[repo_id]["status"] = "failed"
            state.repositories[repo_id]["error_message"] = error_message
        return []

    if upper.startswith("UPDATE REPOSITORIES SET STATUS = 'READY'"):
        (
            file_count,
            chunk_count,
            commit_sha,
            embedding_model,
            embedding_dim,
            repo_id,
        ) = params
        repo = state.repositories[repo_id]
        repo["status"] = "ready"
        repo["error_message"] = None
        repo["file_count"] = file_count
        repo["chunk_count"] = chunk_count
        if commit_sha is not None:
            repo["commit_sha"] = commit_sha
        repo["embedding_model"] = embedding_model
        repo["embedding_dim"] = embedding_dim
        return []

    if upper.startswith("DELETE FROM CORPUS_STATS WHERE REPO_ID"):
        (repo_id,) = params
        state.corpus_stats = {
            k: v for k, v in state.corpus_stats.items() if k[0] != repo_id
        }
        return []

    if upper.startswith("DELETE FROM CHUNKS WHERE REPO_ID"):
        (repo_id,) = params
        state.chunks = {k: v for k, v in state.chunks.items() if v["repo_id"] != repo_id}
        return []

    if upper.startswith("DELETE FROM DOCUMENTS WHERE REPO_ID"):
        (repo_id,) = params
        state.documents = {
            k: v for k, v in state.documents.items() if v["repo_id"] != repo_id
        }
        return []

    if upper.startswith("INSERT INTO DOCUMENTS"):
        doc_id, repo_id, file_path, language, content_hash, line_count, raw_content = (
            params
        )
        for existing in state.documents.values():
            if existing["repo_id"] == repo_id and existing["file_path"] == file_path:
                raise RuntimeError(
                    f"duplicate key value violates unique constraint (repo_id, file_path): {file_path}"
                )
        state.documents[doc_id] = {
            "id": doc_id,
            "repo_id": repo_id,
            "file_path": file_path,
            "language": language,
            "content_hash": content_hash,
            "line_count": line_count,
            "raw_content": raw_content,
        }
        return []

    if upper.startswith("INSERT INTO CHUNKS"):
        if state.fail_on_chunk_insert:
            raise RuntimeError("simulated chunk insert failure")
        (
            chunk_id,
            repo_id,
            document_id,
            file_path,
            chunk_size_config,
            chunk_index,
            symbol_name,
            start_line,
            end_line,
            content,
            token_count,
            embedding,
        ) = params
        assert "FILE_PATH" in upper
        state.chunks[chunk_id] = {
            "id": chunk_id,
            "repo_id": repo_id,
            "document_id": document_id,
            "file_path": file_path,
            "chunk_size_config": chunk_size_config,
            "chunk_index": chunk_index,
            "symbol_name": symbol_name,
            "start_line": start_line,
            "end_line": end_line,
            "content": content,
            "token_count": token_count,
            "embedding": embedding,
        }
        return []

    if upper.startswith("INSERT INTO CORPUS_STATS"):
        repo_id, chunk_size_config, total_chunks, avg_token_count = params
        state.corpus_stats[(repo_id, chunk_size_config)] = {
            "repo_id": repo_id,
            "chunk_size_config": chunk_size_config,
            "total_chunks": total_chunks,
            "avg_token_count": avg_token_count,
        }
        return []

    if upper.startswith("SELECT ID, NAME, SOURCE_TYPE") and "WHERE ID = %S" in upper:
        (repo_id,) = params
        repo = state.repositories.get(repo_id)
        if repo is None:
            return []
        return [_repo_row(repo)]

    if upper.startswith("SELECT ID, NAME, SOURCE_TYPE"):
        return [_repo_row(r) for r in state.repositories.values()]

    if upper.startswith("SELECT FILE_PATH, LANGUAGE, LINE_COUNT, CONTENT_HASH FROM DOCUMENTS"):
        (repo_id,) = params
        docs = sorted(
            (d for d in state.documents.values() if d["repo_id"] == repo_id),
            key=lambda d: d["file_path"],
        )
        return [
            (d["file_path"], d["language"], d["line_count"], d["content_hash"])
            for d in docs
        ]

    if upper.startswith("SELECT CHUNK_SIZE_CONFIG FROM CORPUS_STATS"):
        (repo_id,) = params
        sizes = sorted(
            k[1] for k in state.corpus_stats if k[0] == repo_id
        )
        return [(s,) for s in sizes]

    if upper.startswith(
        "SELECT FILE_PATH, LANGUAGE, LINE_COUNT, CONTENT_HASH, RAW_CONTENT FROM DOCUMENTS"
    ):
        repo_id, file_path = params
        for d in state.documents.values():
            if d["repo_id"] == repo_id and d["file_path"] == file_path:
                return [
                    (
                        d["file_path"],
                        d["language"],
                        d["line_count"],
                        d["content_hash"],
                        d["raw_content"],
                    )
                ]
        return []

    if upper.startswith("DELETE FROM REPOSITORIES WHERE ID = %S"):
        (repo_id,) = params
        if repo_id not in state.repositories:
            return []
        del state.repositories[repo_id]
        state.documents = {
            k: v for k, v in state.documents.items() if v["repo_id"] != repo_id
        }
        state.chunks = {k: v for k, v in state.chunks.items() if v["repo_id"] != repo_id}
        state.corpus_stats = {
            k: v for k, v in state.corpus_stats.items() if k[0] != repo_id
        }
        return [(repo_id,)]

    raise AssertionError(f"Unhandled SQL in fake DB: {norm}")


def _repo_row(repo: dict[str, Any]) -> tuple[Any, ...]:
    return (
        repo["id"],
        repo["name"],
        repo["source_type"],
        repo["source_uri"],
        repo["branch"],
        repo["commit_sha"],
        repo["embedding_model"],
        repo["embedding_dim"],
        repo["status"],
        repo["error_message"],
        repo["file_count"],
        repo["chunk_count"],
        repo["created_at"],
        repo["updated_at"],
    )


class _FakeConn:
    def __init__(self, state: _InMemoryState) -> None:
        self._state = state
        self._tx_active = False

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self._state, self._tx_active)

    async def execute(self, query: str, params: Any = None) -> _FakeCursor:
        cur = _FakeCursor(self._state, self._tx_active)
        await cur.execute(query, params)
        return cur

    @asynccontextmanager
    async def transaction(self):
        snapshot_repos = {k: dict(v) for k, v in self._state.repositories.items()}
        snapshot_docs = {k: dict(v) for k, v in self._state.documents.items()}
        snapshot_chunks = {k: dict(v) for k, v in self._state.chunks.items()}
        snapshot_stats = {k: dict(v) for k, v in self._state.corpus_stats.items()}
        self._tx_active = True
        try:
            yield self
        except Exception:
            self._state.repositories = snapshot_repos
            self._state.documents = snapshot_docs
            self._state.chunks = snapshot_chunks
            self._state.corpus_stats = snapshot_stats
            raise
        finally:
            self._tx_active = False

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakePool:
    def __init__(self, state: _InMemoryState) -> None:
        self._state = state

    def connection(self) -> _FakeConn:
        return _FakeConn(self._state)


class _FakeDatabase:
    def __init__(self) -> None:
        self.state = _InMemoryState()
        self.pool = _FakePool(self.state)
        self.opened = False
        self.closed = False

    async def open(self) -> None:
        self.opened = True

    async def close(self) -> None:
        self.closed = True

    async def init_schema(self, embedding_dim: int) -> None:
        pass

    async def verify_embedding_dimension(self, expected_dim: int) -> int:
        return expected_dim


def _build_zip(entries: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _build_symlink_zip(link_name: str, target: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo(link_name)
        info.create_system = 3  # Unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, target)
    return buf.getvalue()


def test_extract_zip_rejects_path_traversal(tmp_path: Path):
    payload = _build_zip({"../../evil.py": "print('pwn')"})
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_zip_safely(payload, tmp_path, max_bytes=10_000, max_files=10)
    assert list(tmp_path.iterdir()) == []


def test_extract_zip_rejects_absolute_windows_and_symlink_entries(tmp_path: Path):
    abs_zip = _build_zip({"/etc/passwd": "root:x:0:0"})
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_zip_safely(abs_zip, tmp_path, max_bytes=10_000, max_files=10)

    win_zip = _build_zip({"C:/evil.py": "print(1)"})
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_zip_safely(win_zip, tmp_path, max_bytes=10_000, max_files=10)

    sym_zip = _build_symlink_zip("src/link.py", "/etc/passwd")
    with pytest.raises(ValueError, match="Unsafe path"):
        extract_zip_safely(sym_zip, tmp_path, max_bytes=10_000, max_files=10)


def test_extract_zip_rejects_oversized_and_too_many_files(tmp_path: Path):
    big_zip = _build_zip({"a.txt": "x" * 20_000})
    with pytest.raises(UploadTooLargeError):
        extract_zip_safely(big_zip, tmp_path, max_bytes=5_000, max_files=10)

    # Small compressed archive whose decompressed content exceeds max_bytes.
    bomb_zip = _build_zip({"bomb.txt": "a" * 50_000})
    assert len(bomb_zip) < 2_000
    with pytest.raises(UploadTooLargeError):
        extract_zip_safely(bomb_zip, tmp_path, max_bytes=5_000, max_files=10)

    many_zip = _build_zip({f"f{i}.py": "x = 1\n" for i in range(5)})
    with pytest.raises(UploadTooLargeError):
        extract_zip_safely(many_zip, tmp_path, max_bytes=10_000, max_files=3)


def test_extract_zip_valid_archive(tmp_path: Path):
    payload = _build_zip({"repo/src/main.py": "def hi():\n    return 1\n"})
    dest = tmp_path / "out"
    result = extract_zip_safely(payload, dest, max_bytes=10_000, max_files=10)
    assert result == dest.resolve()
    assert (dest / "repo" / "src" / "main.py").read_text(encoding="utf-8") == (
        "def hi():\n    return 1\n"
    )


def test_save_uploaded_files_safely_valid_and_rejections(tmp_path: Path):
    dest = tmp_path / "uploads"
    save_uploaded_files_safely(
        [("src/app.py", b"def run():\n    return True\n")],
        dest,
        max_bytes=10_000,
        max_files=10,
    )
    assert (dest / "src" / "app.py").exists()

    with pytest.raises(ValueError, match="Unsafe path"):
        save_uploaded_files_safely(
            [("../escape.py", b"x = 1")], tmp_path / "bad1", max_bytes=10_000, max_files=10
        )

    with pytest.raises(UploadTooLargeError):
        save_uploaded_files_safely(
            [("a.py", b"x" * 200)], tmp_path / "bad2", max_bytes=100, max_files=10
        )

    with pytest.raises(UploadTooLargeError):
        save_uploaded_files_safely(
            [("a.py", b"1"), ("b.py", b"2")], tmp_path / "bad3", max_bytes=100, max_files=1
        )


def test_load_local_directory_skips_ignored_and_binary(tmp_path: Path):
    (tmp_path / "node_modules" / "a.js").parent.mkdir(parents=True)
    (tmp_path / "node_modules" / "a.js").write_text("x", encoding="utf-8")
    (tmp_path / ".git" / "config").parent.mkdir(parents=True)
    (tmp_path / ".git" / "config").write_text("core", encoding="utf-8")
    (tmp_path / "__pycache__" / "mod.py").parent.mkdir(parents=True)
    (tmp_path / "__pycache__" / "mod.py").write_text("x = 1", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
    (tmp_path / "fake.txt").write_bytes(b"hello\x00world")
    (tmp_path / "bad_utf8.py").write_bytes(b"\xff\xfe\x00\x01")
    outside = tmp_path.parent / f"{tmp_path.name}_outside.py"
    outside.write_text("secret = 1", encoding="utf-8")
    try:
        (tmp_path / "symlink.py").symlink_to(outside)
        (tmp_path / "src" / "app.py").parent.mkdir()
        code = "def ok():\n    return 1\n"
        (tmp_path / "src" / "app.py").write_text(code, encoding="utf-8")
        files = load_local_directory(tmp_path)
    finally:
        outside.unlink(missing_ok=True)

    assert [f.file_path for f in files] == ["src/app.py"]
    loaded = files[0]
    assert isinstance(loaded, LoadedFile)
    assert loaded.language == "python"
    assert loaded.line_count == 2
    assert loaded.raw_content == code
    assert loaded.content_hash == hashlib.sha256(code.encode("utf-8")).hexdigest()


def test_resolve_local_repo_path_and_github_url_validation(tmp_path: Path):
    root = tmp_path / "repos"
    repo = root / "sample"
    repo.mkdir(parents=True)
    assert resolve_local_repo_path("sample", str(root)) == repo.resolve()
    assert resolve_local_repo_path(str(repo), str(root)) == repo.resolve()

    with pytest.raises(ValueError, match="within"):
        resolve_local_repo_path("../../etc", str(root))
    with pytest.raises(FileNotFoundError):
        resolve_local_repo_path("missing", str(root))

    assert validate_github_url("https://github.com/org/repo.git") == (
        "https://github.com/org/repo.git"
    )
    for bad in [
        "file:///etc/passwd",
        "http://github.com/org/repo",
        "--upload-pack=sh",
        "https://evil.com/org/repo",
        "https://github.com/",
    ]:
        with pytest.raises(ValueError):
            validate_github_url(bad)


def test_clone_github_repo_shallow_clone_and_sha(monkeypatch, tmp_path: Path):
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="abc123def\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    sha = clone_github_repo("https://github.com/org/repo", "main", tmp_path / "clone")
    assert sha == "abc123def"
    assert calls[0][0][:5] == ["git", "clone", "--depth", "1", "--branch"]
    assert "main" in calls[0][0]
    assert "--" in calls[0][0]
    assert calls[0][1]["env"]["GIT_TERMINAL_PROMPT"] == "0"
    calls.clear()

    def _fake_fail(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="repository not found")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError, match="repository not found"):
        clone_github_repo("https://github.com/org/missing", None, tmp_path / "fail")


async def test_ingestion_service_empty_directory_skips_embedding(tmp_path: Path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    db = _FakeDatabase()
    embedder = _StubEmbeddingProvider(dim=4)
    service = IngestionService(
        db=db,
        embedding_provider=embedder,
        settings=Settings(_env_file=None, embedding_dim=4),
    )
    repo_id = uuid4()
    await service.ingest_directory(repo_id, empty_dir, [256, 512])
    assert db.state.repositories[repo_id]["status"] == "ready"
    assert db.state.repositories[repo_id]["file_count"] == 0
    assert db.state.repositories[repo_id]["chunk_count"] == 0
    assert embedder.calls == []
    assert db.state.corpus_stats[(repo_id, 256)]["total_chunks"] == 0
    assert db.state.corpus_stats[(repo_id, 512)]["avg_token_count"] == 0.0


async def test_ingestion_service_atomic_replace_and_failure_preserves_data(
    tmp_path: Path,
):
    repo_dir = tmp_path / "proj"
    repo_dir.mkdir()
    (repo_dir / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Proj\n\nOverview text.\n", encoding="utf-8")

    db = _FakeDatabase()
    settings = Settings(_env_file=None, embedding_dim=4, local_repos_root=str(tmp_path))
    embedder = _StubEmbeddingProvider(dim=4)
    service = IngestionService(db=db, embedding_provider=embedder, settings=settings)

    repo_id = uuid4()
    await service.ingest_directory(repo_id, repo_dir, [256, 512])

    repo = db.state.repositories[repo_id]
    assert repo["status"] == "ready"
    assert repo["file_count"] == 2
    assert repo["chunk_count"] > 0
    assert {d["file_path"] for d in db.state.documents.values()} == {
        "README.md",
        "a.py",
    }
    assert all("file_path" in c and c["file_path"] for c in db.state.chunks.values())
    assert (repo_id, 256) in db.state.corpus_stats
    assert (repo_id, 512) in db.state.corpus_stats
    assert any(
        "ON CONFLICT (repo_id, chunk_size_config) DO UPDATE" in sql
        for sql in db.state.executed_sql
    )
    assert any(sql.upper() == "ANALYZE CHUNKS" for sql in db.state.executed_sql)

    # Re-ingest with changed file set: delete README.md, add b.py.
    (repo_dir / "README.md").unlink()
    (repo_dir / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    await service.ingest_directory(repo_id, repo_dir, [512])

    assert db.state.repositories[repo_id]["status"] == "ready"
    assert {d["file_path"] for d in db.state.documents.values()} == {"a.py", "b.py"}
    assert all(c["chunk_size_config"] == 512 for c in db.state.chunks.values())
    assert list(db.state.corpus_stats.keys()) == [(repo_id, 512)]

    # Failing re-ingest must preserve committed documents/chunks/stats.
    prior_docs = dict(db.state.documents)
    prior_chunks = dict(db.state.chunks)
    prior_stats = dict(db.state.corpus_stats)
    failing_service = IngestionService(
        db=db,
        embedding_provider=_StubEmbeddingProvider(dim=4, fail_on_call=1),
        settings=settings,
    )
    with pytest.raises(RuntimeError, match="embedding backend exploded"):
        await failing_service.ingest_directory(repo_id, repo_dir, [256])

    assert db.state.repositories[repo_id]["status"] == "failed"
    assert "embedding backend exploded" in db.state.repositories[repo_id]["error_message"]
    assert db.state.documents == prior_docs
    assert db.state.chunks == prior_chunks
    assert db.state.corpus_stats == prior_stats

    # Failing inside DB transaction must roll back without orphaned/partial rows.
    db.state.fail_on_chunk_insert = True
    with pytest.raises(RuntimeError, match="simulated chunk insert failure"):
        await service.ingest_directory(repo_id, repo_dir, [256])
    assert db.state.repositories[repo_id]["status"] == "failed"
    assert db.state.documents == prior_docs
    assert db.state.chunks == prior_chunks
    assert db.state.corpus_stats == prior_stats


async def test_api_repos_ingest_upload_inspect_and_delete(tmp_path: Path, monkeypatch):
    repo_dir = tmp_path / "local_proj"
    repo_dir.mkdir()
    (repo_dir / "main.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    db = _FakeDatabase()
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        local_repos_root=str(tmp_path),
        max_upload_bytes=10_000,
        max_upload_files=3,
    )
    app = create_app(
        settings=settings,
        db=db,
        embedding_provider=_StubEmbeddingProvider(dim=4),
        llm_provider=_StubLLMProvider(),
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        # Local path escaping root -> 400
        bad_local = await client.post(
            "/api/repos/ingest",
            json={"source_type": "local", "source_uri": "../../etc"},
        )
        assert bad_local.status_code == 400

        # Missing local path -> 404
        missing_local = await client.post(
            "/api/repos/ingest",
            json={"source_type": "local", "source_uri": "does_not_exist"},
        )
        assert missing_local.status_code == 404

        # Invalid GitHub URL -> 400
        bad_gh = await client.post(
            "/api/repos/ingest",
            json={"source_type": "github", "source_uri": "file:///etc/passwd"},
        )
        assert bad_gh.status_code == 400

        # Valid local ingest -> 202 and completes in background task
        resp = await client.post(
            "/api/repos/ingest",
            json={
                "source_type": "local",
                "source_uri": "local_proj",
                "name": "Local Project",
                "chunk_sizes": [256, 512],
            },
        )
        assert resp.status_code == 202
        repo_id = resp.json()["repo_id"]
        assert resp.json()["status"] == "pending"

        # List repositories
        listed = await client.get("/api/repos")
        assert listed.status_code == 200
        assert any(
            r["id"] == repo_id and r["status"] == "ready" for r in listed.json()
        )

        # Repo detail + file tree
        detail = await client.get(f"/api/repos/{repo_id}")
        assert detail.status_code == 200
        assert detail.json()["file_count"] == 1
        assert [f["file_path"] for f in detail.json()["files"]] == ["main.py"]
        assert detail.json()["chunk_sizes"] == [256, 512]

        # Read file content + traversal rejection
        file_resp = await client.get(
            f"/api/repos/{repo_id}/file", params={"path": "main.py"}
        )
        assert file_resp.status_code == 200
        assert file_resp.json()["raw_content"] == "def greet():\n    return 'hi'\n"
        assert file_resp.json()["line_count"] == 2

        bad_file = await client.get(
            f"/api/repos/{repo_id}/file", params={"path": "../secret.py"}
        )
        assert bad_file.status_code == 400

        # Upload traversal zip -> 400
        evil_zip = _build_zip({"../../evil.py": "print('pwn')"})
        evil_resp = await client.post(
            "/api/repos/upload",
            data={"name": "Evil"},
            files={"archive": ("evil.zip", evil_zip, "application/zip")},
        )
        assert evil_resp.status_code == 400

        # Upload symlink zip -> 400
        sym_zip = _build_symlink_zip("link.py", "/etc/passwd")
        sym_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("sym.zip", sym_zip, "application/zip")},
        )
        assert sym_resp.status_code == 400

        # Upload oversized zip -> 413
        oversized_bytes = _build_zip({"big.txt": "z" * 40_000})
        oversized_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("big.zip", oversized_bytes, "application/zip")},
        )
        assert oversized_resp.status_code == 413

        # Upload too many files -> 413
        too_many_bytes = _build_zip({f"f{i}.py": "x = 1" for i in range(4)})
        too_many_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("many.zip", too_many_bytes, "application/zip")},
        )
        assert too_many_resp.status_code == 413

        # Upload valid zip -> 202 and indexed
        valid_zip = _build_zip({"pkg/util.py": "def add(a, b):\n    return a + b\n"})
        up_resp = await client.post(
            "/api/repos/upload",
            data={"name": "Uploaded Zip", "chunk_sizes": "[512]"},
            files={"archive": ("sample.zip", valid_zip, "application/zip")},
        )
        assert up_resp.status_code == 202
        up_id = up_resp.json()["repo_id"]
        up_detail = await client.get(f"/api/repos/{up_id}")
        assert up_detail.status_code == 200
        assert up_detail.json()["source_type"] == "upload"
        assert up_detail.json()["status"] == "ready"
        assert [f["file_path"] for f in up_detail.json()["files"]] == ["pkg/util.py"]

        # Multi-file upload traversal -> 400
        bad_multi = await client.post(
            "/api/repos/upload",
            files=[("files", ("../evil.py", b"x = 1", "text/plain"))],
        )
        assert bad_multi.status_code == 400

        # Corrupt zip -> 400, missing/both archive & files -> 400, bad chunk_sizes -> 400
        corrupt_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("bad.zip", b"not-a-zip", "application/zip")},
        )
        assert corrupt_resp.status_code == 400
        assert (await client.post("/api/repos/upload", data={"name": "Empty"})).status_code == 400
        assert (
            await client.post(
                "/api/repos/upload",
                files=[
                    ("archive", ("a.zip", valid_zip, "application/zip")),
                    ("files", ("a.py", b"x = 1", "text/plain")),
                ],
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/repos/upload",
                data={"chunk_sizes": "abc"},
                files={"archive": ("sample.zip", valid_zip, "application/zip")},
            )
        ).status_code == 400
        assert (
            await client.post(
                "/api/repos/ingest",
                json={"source_type": "local", "source_uri": "local_proj", "chunk_sizes": []},
            )
        ).status_code == 400

        # Valid multi-file upload with comma-separated chunk sizes + temp cleanup check
        created_tmp_dirs: list[Path] = []
        import tempfile

        real_mkdtemp = tempfile.mkdtemp

        def _spy_mkdtemp(*args, **kwargs):
            created = real_mkdtemp(*args, **kwargs)
            created_tmp_dirs.append(Path(created))
            return created

        monkeypatch.setattr("app.api.repos.tempfile.mkdtemp", _spy_mkdtemp)
        multi_resp = await client.post(
            "/api/repos/upload",
            data={"name": "Multi Upload", "chunk_sizes": "256,512"},
            files=[("files", ("pkg/hello.py", b"def hello():\n    return 42\n", "text/plain"))],
        )
        assert multi_resp.status_code == 202
        multi_id = multi_resp.json()["repo_id"]
        multi_detail = await client.get(f"/api/repos/{multi_id}")
        assert multi_detail.status_code == 200
        assert multi_detail.json()["status"] == "ready"
        assert multi_detail.json()["chunk_sizes"] == [256, 512]
        assert created_tmp_dirs and all(not d.exists() for d in created_tmp_dirs)

        # Missing file / repo -> 404
        assert (
            await client.get(f"/api/repos/{repo_id}/file", params={"path": "nope.py"})
        ).status_code == 404
        assert (await client.delete(f"/api/repos/{uuid4()}")).status_code == 404

        # Valid GitHub ingest -> 202 using mocked clone
        def _fake_clone(url: str, branch: str | None, dest: Path) -> str:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "README.md").write_text("# GH\n\nHello.\n", encoding="utf-8")
            return "deadbeef"

        monkeypatch.setattr("app.ingestion.service.clone_github_repo", _fake_clone)
        gh_resp = await client.post(
            "/api/repos/ingest",
            json={
                "source_type": "github",
                "source_uri": "https://github.com/org/demo",
                "branch": "main",
            },
        )
        assert gh_resp.status_code == 202
        gh_id = gh_resp.json()["repo_id"]
        gh_detail = await client.get(f"/api/repos/{gh_id}")
        assert gh_detail.status_code == 200
        assert gh_detail.json()["status"] == "ready"
        assert gh_detail.json()["commit_sha"] == "deadbeef"

        # Delete repository
        del_resp = await client.delete(f"/api/repos/{repo_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert (await client.get(f"/api/repos/{repo_id}")).status_code == 404


async def test_app_lifespan_wires_state_and_rejects_dim_mismatch():
    db = _FakeDatabase()
    settings = Settings(_env_file=None, embedding_dim=4)
    embedder = _StubEmbeddingProvider(dim=4)
    llm = _StubLLMProvider()
    app = create_app(
        settings=settings, db=db, embedding_provider=embedder, llm_provider=llm
    )
    async with app.router.lifespan_context(app):
        assert app.state.embedding_provider is embedder
        assert app.state.llm_provider is llm
        assert isinstance(app.state.ingestion_service, IngestionService)

    bad_app = create_app(
        settings=Settings(_env_file=None, embedding_dim=384),
        db=db,
        embedding_provider=_StubEmbeddingProvider(dim=4),
        llm_provider=llm,
    )
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        async with bad_app.router.lifespan_context(bad_app):
            pass


async def test_deleted_repo_does_not_resurrect_during_background_ingestion(
    tmp_path: Path, monkeypatch
):
    upload_dir = tmp_path / "upload_stage"
    upload_dir.mkdir()
    (upload_dir / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    db = _FakeDatabase()
    settings = Settings(_env_file=None, embedding_dim=4, local_repos_root=str(tmp_path))
    embedder = _StubEmbeddingProvider(dim=4)
    service = IngestionService(db=db, embedding_provider=embedder, settings=settings)

    # Case 1: Deleted after 202 Accepted before run_directory_job executes.
    deleted_dir_id = await service.create_repository(
        name="Temp Upload",
        source_type="upload",
        source_uri="upload://temp.zip",
    )
    del db.state.repositories[deleted_dir_id]
    await service.run_directory_job(
        deleted_dir_id, upload_dir, [512], cleanup_dir=upload_dir
    )
    assert deleted_dir_id not in db.state.repositories
    assert db.state.documents == {}
    assert db.state.chunks == {}
    assert db.state.corpus_stats == {}
    assert embedder.calls == []
    assert not upload_dir.exists()

    # Case 2: Deleted before run_github_job starts -> skips clone, no resurrection.
    clone_called = False

    def _unexpected_clone(url: str, branch: str | None, dest: Path) -> str:
        nonlocal clone_called
        clone_called = True
        return "abc"

    monkeypatch.setattr("app.ingestion.service.clone_github_repo", _unexpected_clone)
    deleted_gh_id = await service.create_repository(
        name="Deleted GH",
        source_type="github",
        source_uri="https://github.com/org/deleted",
    )
    del db.state.repositories[deleted_gh_id]
    await service.run_github_job(
        deleted_gh_id, "https://github.com/org/deleted", "main", [512]
    )
    assert clone_called is False
    assert deleted_gh_id not in db.state.repositories

    # Case 3: Deleted while git clone is in flight -> ingest_directory aborts cleanly.
    cloning_id = await service.create_repository(
        name="Mid-Clone Delete",
        source_type="github",
        source_uri="https://github.com/org/mid-clone",
    )

    def _clone_and_delete(url: str, branch: str | None, dest: Path) -> str:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "mod.py").write_text("x = 1\n", encoding="utf-8")
        del db.state.repositories[cloning_id]
        return "cafebabe"

    monkeypatch.setattr("app.ingestion.service.clone_github_repo", _clone_and_delete)
    await service.run_github_job(
        cloning_id, "https://github.com/org/mid-clone", "main", [512]
    )
    assert cloning_id not in db.state.repositories
    assert db.state.documents == {}
    assert db.state.chunks == {}
    assert db.state.corpus_stats == {}
    assert embedder.calls == []

    # Case 4: Deleted while embedding is running -> final tx lock check aborts cleanly.
    class _DeletingEmbedder(_StubEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            db.state.repositories.pop(mid_embed_id, None)
            return super().embed_documents(texts)

    mid_dir = tmp_path / "mid_embed"
    mid_dir.mkdir()
    (mid_dir / "file.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    mid_embed_service = IngestionService(
        db=db, embedding_provider=_DeletingEmbedder(dim=4), settings=settings
    )
    mid_embed_id = await mid_embed_service.create_repository(
        name="Mid-Embed Delete",
        source_type="upload",
        source_uri="upload://mid.zip",
    )
    await mid_embed_service.run_directory_job(
        mid_embed_id, mid_dir, [512], cleanup_dir=mid_dir
    )
    assert mid_embed_id not in db.state.repositories
    assert db.state.documents == {}
    assert db.state.chunks == {}
    assert db.state.corpus_stats == {}
    assert not mid_dir.exists()


async def test_upload_offloads_archive_extraction_and_writes_to_thread(monkeypatch):
    real_to_thread = asyncio.to_thread
    thread_calls: list[str] = []

    async def _spy_to_thread(func, *args, **kwargs):
        thread_calls.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("app.api.repos.asyncio.to_thread", _spy_to_thread)

    db = _FakeDatabase()
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        max_upload_bytes=10_000,
        max_upload_files=10,
    )
    app = create_app(
        settings=settings,
        db=db,
        embedding_provider=_StubEmbeddingProvider(dim=4),
        llm_provider=_StubLLMProvider(),
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        valid_zip = _build_zip({"src/mod.py": "def ok():\n    return 1\n"})
        zip_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("ok.zip", valid_zip, "application/zip")},
        )
        assert zip_resp.status_code == 202
        assert "extract_zip_safely" in thread_calls

        thread_calls.clear()
        multi_resp = await client.post(
            "/api/repos/upload",
            files=[("files", ("src/a.py", b"x = 1\n", "text/plain"))],
        )
        assert multi_resp.status_code == 202
        assert "save_uploaded_files_safely" in thread_calls

        thread_calls.clear()
        bad_zip = _build_zip({"../../evil.py": "print(1)"})
        bad_resp = await client.post(
            "/api/repos/upload",
            files={"archive": ("evil.zip", bad_zip, "application/zip")},
        )
        assert bad_resp.status_code == 400
        assert "extract_zip_safely" in thread_calls
        assert "_rmtree_ignore_errors" in thread_calls
