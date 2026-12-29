import asyncio
import logging
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

from app.core.config import Settings
from app.db.pool import Database, assert_schema_dimension_matches
from app.ingestion.chunker import ChunkRecord, chunk_file
from app.ingestion.loader import (
    LoadedFile,
    clone_github_repo,
    download_github_zipball,
    load_local_directory,
)
from app.providers.base import EmbeddingProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _PreparedChunk:
    chunk_id: UUID
    document_id: UUID
    file_path: str
    chunk_size_config: int
    record: ChunkRecord


def _rmtree_ignore_errors(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _format_vector_literal(vector: list[float], expected_dim: int) -> str:
    if len(vector) != expected_dim:
        raise RuntimeError(
            f"Embedding vector dimension mismatch: expected {expected_dim}, got {len(vector)}"
        )
    parts: list[str] = []
    for value in vector:
        num = float(value)
        if not math.isfinite(num):
            raise RuntimeError("Embedding provider returned non-finite float value")
        parts.append(repr(num))
    return "[" + ",".join(parts) + "]"


def normalize_chunk_sizes(chunk_sizes: list[int]) -> list[int]:
    """Validate and deduplicate requested chunk sizes while preserving order."""
    if not chunk_sizes:
        raise ValueError("chunk_sizes must contain at least one positive integer")
    deduped: list[int] = []
    seen: set[int] = set()
    for size in chunk_sizes:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {size!r}")
        if size not in seen:
            seen.add(size)
            deduped.append(size)
    return deduped


class IngestionService:
    """Coordinates file loading, language-aware chunking, embedding, and atomic DB replacement."""

    def __init__(
        self,
        db: Database,
        embedding_provider: EmbeddingProvider,
        settings: Settings,
        *,
        embed_batch_size: int = 64,
    ) -> None:
        if embed_batch_size <= 0:
            raise ValueError("embed_batch_size must be positive")
        self._db = db
        self._embedding_provider = embedding_provider
        self._settings = settings
        self._embed_batch_size = embed_batch_size

    async def create_repository(
        self,
        *,
        repo_id: UUID | None = None,
        name: str,
        source_type: str,
        source_uri: str,
        branch: str | None = None,
        commit_sha: str | None = None,
        status: str = "pending",
    ) -> UUID:
        """Insert a new repository tracking row before launching background ingestion."""
        resolved_id = repo_id or uuid4()
        async with self._db.pool.connection() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO repositories (
                    id, name, source_type, source_uri, branch, commit_sha,
                    embedding_model, embedding_dim, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    resolved_id,
                    name,
                    source_type,
                    source_uri,
                    branch,
                    commit_sha,
                    self._settings.embedding_model,
                    self._settings.embedding_dim,
                    status,
                ),
            )
        return resolved_id

    async def _mark_indexing(
        self,
        repo_id: UUID,
        directory: Path,
        *,
        name: str | None,
        source_type: str | None,
        source_uri: str | None,
        branch: str | None,
        commit_sha: str | None,
        create_if_missing: bool = True,
    ) -> bool:
        params = {
            "id": repo_id,
            "name": name,
            "default_name": directory.name or str(repo_id),
            "source_type": source_type,
            "default_source_type": "local",
            "source_uri": source_uri,
            "default_source_uri": str(directory.resolve()),
            "branch": branch,
            "commit_sha": commit_sha,
            "embedding_model": self._settings.embedding_model,
            "embedding_dim": self._settings.embedding_dim,
            "status": "indexing",
            "error_message": None,
        }
        async with self._db.pool.connection() as conn, conn.transaction():
            if not create_if_missing:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE repositories
                        SET name = COALESCE(%(name)s, name),
                            source_type = COALESCE(%(source_type)s, source_type),
                            source_uri = COALESCE(%(source_uri)s, source_uri),
                            branch = COALESCE(%(branch)s, branch),
                            commit_sha = COALESCE(%(commit_sha)s, commit_sha),
                            embedding_model = %(embedding_model)s,
                            embedding_dim = %(embedding_dim)s,
                            status = %(status)s,
                            error_message = NULL,
                            updated_at = now()
                        WHERE id = %(id)s
                        RETURNING id
                        """,
                        params,
                    )
                    return (await cur.fetchone()) is not None

            await conn.execute(
                """
                INSERT INTO repositories (
                    id, name, source_type, source_uri, branch, commit_sha,
                    embedding_model, embedding_dim, status, error_message
                )
                VALUES (
                    %(id)s,
                    COALESCE(%(name)s, %(default_name)s),
                    COALESCE(%(source_type)s, %(default_source_type)s),
                    COALESCE(%(source_uri)s, %(default_source_uri)s),
                    %(branch)s,
                    %(commit_sha)s,
                    %(embedding_model)s,
                    %(embedding_dim)s,
                    %(status)s,
                    %(error_message)s
                )
                ON CONFLICT (id) DO UPDATE SET
                    name = COALESCE(%(name)s, repositories.name),
                    source_type = COALESCE(%(source_type)s, repositories.source_type),
                    source_uri = COALESCE(%(source_uri)s, repositories.source_uri),
                    branch = COALESCE(%(branch)s, repositories.branch),
                    commit_sha = COALESCE(%(commit_sha)s, repositories.commit_sha),
                    embedding_model = EXCLUDED.embedding_model,
                    embedding_dim = EXCLUDED.embedding_dim,
                    status = EXCLUDED.status,
                    error_message = NULL,
                    updated_at = now()
                """,
                params,
            )
            return True

    async def _mark_failed(self, repo_id: UUID, message: str) -> None:
        truncated = message[:2000]
        try:
            async with self._db.pool.connection() as conn, conn.transaction():
                await conn.execute(
                    """
                    UPDATE repositories
                    SET status = 'failed', error_message = %s, updated_at = now()
                    WHERE id = %s
                    """,
                    (truncated, repo_id),
                )
        except Exception:
            logger.exception("Failed to record failed status for repo %s", repo_id)

    def _chunk_loaded_files(
        self,
        loaded_files: list[LoadedFile],
        chunk_sizes: list[int],
    ) -> tuple[list[tuple[UUID, LoadedFile]], list[_PreparedChunk], dict[int, tuple[int, float]]]:
        doc_rows: list[tuple[UUID, LoadedFile]] = []
        prepared_chunks: list[_PreparedChunk] = []
        size_token_totals: dict[int, list[int]] = {size: [] for size in chunk_sizes}

        for loaded in loaded_files:
            doc_id = uuid4()
            doc_rows.append((doc_id, loaded))
            for size in chunk_sizes:
                records = chunk_file(loaded.file_path, loaded.raw_content, chunk_size=size)
                for record in records:
                    prepared_chunks.append(
                        _PreparedChunk(
                            chunk_id=uuid4(),
                            document_id=doc_id,
                            file_path=loaded.file_path,
                            chunk_size_config=size,
                            record=record,
                        )
                    )
                    size_token_totals[size].append(record.token_count)

        stats_by_size: dict[int, tuple[int, float]] = {}
        for size in chunk_sizes:
            tokens = size_token_totals[size]
            total = len(tokens)
            avg_tokens = (sum(tokens) / total) if total > 0 else 0.0
            stats_by_size[size] = (total, avg_tokens)

        return doc_rows, prepared_chunks, stats_by_size

    def _embed_texts_batched(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        expected_dim = self._embedding_provider.dimension
        formatted: list[str] = []
        for start in range(0, len(texts), self._embed_batch_size):
            batch = texts[start : start + self._embed_batch_size]
            vectors = self._embedding_provider.embed_documents(batch)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings for batch, got {len(vectors)}"
                )
            formatted.extend(_format_vector_literal(vec, expected_dim) for vec in vectors)
        return formatted

    async def _analyze_chunks(self) -> None:
        """Refresh PostgreSQL planner statistics after bulk chunk commits."""
        try:
            async with self._db.pool.connection() as conn, conn.transaction():
                await conn.execute("ANALYZE chunks")
        except Exception:
            logger.warning("Failed to run ANALYZE chunks after ingestion", exc_info=True)

    async def ingest_directory(
        self,
        repo_id: UUID,
        directory: Path,
        chunk_sizes: list[int],
        *,
        name: str | None = None,
        source_type: str | None = None,
        source_uri: str | None = None,
        branch: str | None = None,
        commit_sha: str | None = None,
        cleanup_dir: Path | None = None,
        create_if_missing: bool = True,
    ) -> None:
        """Load, chunk, embed, and atomically replace repository data for repo_id."""
        completed = False
        try:
            deduped_sizes = normalize_chunk_sizes(chunk_sizes)
            assert_schema_dimension_matches(
                db_dim=self._settings.embedding_dim,
                active_dim=self._embedding_provider.dimension,
            )
            exists = await self._mark_indexing(
                repo_id,
                directory,
                name=name,
                source_type=source_type,
                source_uri=source_uri,
                branch=branch,
                commit_sha=commit_sha,
                create_if_missing=create_if_missing,
            )
            if not exists:
                logger.info("Skipping ingestion for deleted repository %s", repo_id)
                return

            loaded_files = await asyncio.to_thread(load_local_directory, directory)
            doc_rows, prepared_chunks, stats_by_size = await asyncio.to_thread(
                self._chunk_loaded_files,
                loaded_files,
                deduped_sizes,
            )
            chunk_texts = [item.record.content for item in prepared_chunks]
            embeddings = await asyncio.to_thread(self._embed_texts_batched, chunk_texts)

            async with self._db.pool.connection() as conn, conn.transaction():
                async with conn.cursor() as lock_cur:
                    await lock_cur.execute(
                        "SELECT id FROM repositories WHERE id = %s FOR UPDATE",
                        (repo_id,),
                    )
                    if (await lock_cur.fetchone()) is None:
                        logger.info(
                            "Repository %s was deleted during ingestion; aborting commit",
                            repo_id,
                        )
                        return

                await conn.execute(
                    "DELETE FROM corpus_stats WHERE repo_id = %s",
                    (repo_id,),
                )
                await conn.execute(
                    "DELETE FROM chunks WHERE repo_id = %s",
                    (repo_id,),
                )
                await conn.execute(
                    "DELETE FROM documents WHERE repo_id = %s",
                    (repo_id,),
                )

                async with conn.cursor() as cur:
                    if doc_rows:
                        await cur.executemany(
                            """
                            INSERT INTO documents (
                                id, repo_id, file_path, language, content_hash, line_count, raw_content
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            """,
                            [
                                (
                                    doc_id,
                                    repo_id,
                                    loaded.file_path,
                                    loaded.language,
                                    loaded.content_hash,
                                    loaded.line_count,
                                    loaded.raw_content,
                                )
                                for doc_id, loaded in doc_rows
                            ],
                        )

                    if prepared_chunks:
                        await cur.executemany(
                            """
                            INSERT INTO chunks (
                                id, repo_id, document_id, file_path, chunk_size_config,
                                chunk_index, symbol_name, start_line, end_line,
                                content, token_count, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                            """,
                            [
                                (
                                    item.chunk_id,
                                    repo_id,
                                    item.document_id,
                                    item.file_path,
                                    item.chunk_size_config,
                                    item.record.chunk_index,
                                    item.record.symbol_name,
                                    item.record.start_line,
                                    item.record.end_line,
                                    item.record.content,
                                    item.record.token_count,
                                    embedding,
                                )
                                for item, embedding in zip(
                                    prepared_chunks, embeddings, strict=True
                                )
                            ],
                        )

                    await cur.executemany(
                        """
                        INSERT INTO corpus_stats (
                            repo_id, chunk_size_config, total_chunks, avg_token_count
                        )
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (repo_id, chunk_size_config) DO UPDATE SET
                            total_chunks = EXCLUDED.total_chunks,
                            avg_token_count = EXCLUDED.avg_token_count
                        """,
                        [
                            (repo_id, size, total_chunks, avg_tokens)
                            for size, (total_chunks, avg_tokens) in stats_by_size.items()
                        ],
                    )

                await conn.execute(
                    """
                    UPDATE repositories
                    SET status = 'ready',
                        error_message = NULL,
                        file_count = %s,
                        chunk_count = %s,
                        commit_sha = COALESCE(%s, commit_sha),
                        embedding_model = %s,
                        embedding_dim = %s,
                        updated_at = now()
                    WHERE id = %s
                    """,
                    (
                        len(doc_rows),
                        len(prepared_chunks),
                        commit_sha,
                        self._settings.embedding_model,
                        self._settings.embedding_dim,
                        repo_id,
                    ),
                )
            completed = True
        except Exception as exc:
            await self._mark_failed(repo_id, str(exc))
            raise
        finally:
            if cleanup_dir is not None:
                await asyncio.to_thread(_rmtree_ignore_errors, cleanup_dir)
        if completed:
            await self._analyze_chunks()

    async def ingest_github(
        self,
        repo_id: UUID,
        url: str,
        branch: str | None,
        chunk_sizes: list[int],
        *,
        create_if_missing: bool = False,
    ) -> None:
        """Clone a GitHub repository to temp storage, ingest it, and clean up the temp directory."""
        clone_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="rag-git-"))
        try:
            exists = await self._mark_indexing(
                repo_id,
                clone_dir,
                name=None,
                source_type="github",
                source_uri=url,
                branch=branch,
                commit_sha=None,
                create_if_missing=create_if_missing,
            )
            if not exists:
                logger.info("Skipping GitHub clone for deleted repository %s", repo_id)
                await asyncio.to_thread(_rmtree_ignore_errors, clone_dir)
                return
            if shutil.which("git"):
                commit_sha = await asyncio.to_thread(clone_github_repo, url, branch, clone_dir)
            else:
                commit_sha = await asyncio.to_thread(
                    download_github_zipball,
                    url,
                    branch,
                    clone_dir,
                    max_files=self._settings.max_upload_files,
                )
        except Exception as exc:
            await self._mark_failed(repo_id, str(exc))
            await asyncio.to_thread(_rmtree_ignore_errors, clone_dir)
            raise

        await self.ingest_directory(
            repo_id,
            clone_dir,
            chunk_sizes,
            source_type="github",
            source_uri=url,
            branch=branch,
            commit_sha=commit_sha,
            cleanup_dir=clone_dir,
            create_if_missing=False,
        )

    async def run_directory_job(
        self,
        repo_id: UUID,
        directory: Path,
        chunk_sizes: list[int],
        *,
        cleanup_dir: Path | None = None,
    ) -> None:
        """Background-task wrapper for local or uploaded directory ingestion."""
        try:
            await self.ingest_directory(
                repo_id,
                directory,
                chunk_sizes,
                cleanup_dir=cleanup_dir,
                create_if_missing=False,
            )
        except Exception:
            logger.exception("Directory ingestion failed for repo %s", repo_id)

    async def run_github_job(
        self,
        repo_id: UUID,
        url: str,
        branch: str | None,
        chunk_sizes: list[int],
    ) -> None:
        """Background-task wrapper for GitHub repository ingestion."""
        try:
            await self.ingest_github(
                repo_id,
                url,
                branch,
                chunk_sizes,
                create_if_missing=False,
            )
        except Exception:
            logger.exception("GitHub ingestion failed for repo %s", repo_id)
