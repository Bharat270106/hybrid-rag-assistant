import asyncio
import json
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field

from app.api.security import require_admin_key
from app.core.config import Settings
from app.db.pool import Database
from app.ingestion.loader import (
    UnsafeArchiveError,
    UploadTooLargeError,
    extract_zip_safely,
    resolve_local_repo_path,
    save_uploaded_files_safely,
    validate_archive_relative_path,
    validate_git_branch,
    validate_github_url,
)
from app.ingestion.service import IngestionService, normalize_chunk_sizes

router = APIRouter(prefix="/api/repos", tags=["repositories"])

_UPLOAD_READ_CHUNK_BYTES = 65_536


class IngestRepoRequest(BaseModel):
    """Request payload for GitHub or container-local repository ingestion."""

    source_type: Literal["github", "local"]
    source_uri: str = Field(..., min_length=1)
    branch: str | None = None
    name: str | None = None
    chunk_sizes: list[int] = Field(default_factory=lambda: [512])


class IngestAcceptedResponse(BaseModel):
    """Immediate 202 response returned when an ingestion job is queued."""

    repo_id: str
    name: str
    source_type: Literal["github", "local", "upload"]
    source_uri: str
    status: str
    chunk_sizes: list[int]


class DocumentFileInfo(BaseModel):
    """File metadata entry returned in repository detail responses."""

    file_path: str
    language: str
    line_count: int
    content_hash: str


class RepositorySummary(BaseModel):
    """Repository record summary."""

    id: str
    name: str
    source_type: str
    source_uri: str
    branch: str | None
    commit_sha: str | None
    embedding_model: str
    embedding_dim: int
    status: str
    error_message: str | None
    file_count: int
    chunk_count: int
    created_at: str
    updated_at: str


class RepositoryDetail(RepositorySummary):
    """Detailed repository view including indexed file tree and chunk size configs."""

    chunk_sizes: list[int]
    files: list[DocumentFileInfo]


class FileContentResponse(BaseModel):
    """Source document content returned for line-highlighted inspection."""

    repo_id: str
    file_path: str
    language: str
    line_count: int
    content_hash: str
    raw_content: str


class DeleteRepositoryResponse(BaseModel):
    """Confirmation payload after deleting a repository."""

    deleted: bool
    repo_id: str


def _serialize_timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _row_to_summary(row: tuple[Any, ...]) -> RepositorySummary:
    return RepositorySummary(
        id=str(row[0]),
        name=row[1],
        source_type=row[2],
        source_uri=row[3],
        branch=row[4],
        commit_sha=row[5],
        embedding_model=row[6],
        embedding_dim=row[7],
        status=row[8],
        error_message=row[9],
        file_count=row[10],
        chunk_count=row[11],
        created_at=_serialize_timestamp(row[12]),
        updated_at=_serialize_timestamp(row[13]),
    )


def _derive_github_name(url: str) -> str:
    path_parts = [part for part in urlparse(url).path.split("/") if part]
    repo_segment = path_parts[-1] if path_parts else "repository"
    return repo_segment.removesuffix(".git") or "repository"


def _parse_chunk_sizes_form(raw_values: list[str] | None) -> list[int]:
    if not raw_values:
        return [512]
    parsed: list[int] = []
    for raw in raw_values:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("["):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid chunk_sizes JSON: {exc}",
                ) from exc
            if not isinstance(data, list):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="chunk_sizes JSON must be a list of positive integers",
                )
            parsed.extend(data)
        else:
            for item in stripped.split(","):
                token = item.strip()
                if not token:
                    continue
                try:
                    parsed.append(int(token))
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid chunk_size value: {token!r}",
                    ) from exc

    if not parsed:
        return [512]
    try:
        return normalize_chunk_sizes(parsed)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc


def _rmtree_ignore_errors(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


async def _read_upload_with_limit(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while data := await upload.read(_UPLOAD_READ_CHUNK_BYTES):
        total += len(data)
        if total > max_bytes:
            raise UploadTooLargeError(
                f"Upload exceeds maximum allowed size of {max_bytes} bytes"
            )
        chunks.append(data)
    return b"".join(chunks)


def _get_state_deps(request: Request) -> tuple[Settings, Database, IngestionService]:
    return (
        request.app.state.settings,
        request.app.state.db,
        request.app.state.ingestion_service,
    )


@router.post(
    "/ingest",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestAcceptedResponse,
    dependencies=[Depends(require_admin_key)],
)
async def ingest_repository(
    payload: IngestRepoRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> IngestAcceptedResponse:
    """Queue asynchronous ingestion for a public GitHub URL or container-local path."""
    settings, db, ingestion_service = _get_state_deps(request)

    try:
        chunk_sizes = normalize_chunk_sizes(payload.chunk_sizes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if payload.source_type == "github":
        try:
            safe_url = validate_github_url(payload.source_uri)
            safe_branch = validate_git_branch(payload.branch)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        repo_name = (payload.name or "").strip() or _derive_github_name(safe_url)
        repo_id = await ingestion_service.create_repository(
            name=repo_name,
            source_type="github",
            source_uri=safe_url,
            branch=safe_branch,
        )
        repo_status = "pending"
        if settings.run_jobs_inline:
            await ingestion_service.run_github_job(
                repo_id,
                safe_url,
                safe_branch,
                chunk_sizes,
            )
            async with db.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM repositories WHERE id = %s",
                    (repo_id,),
                )
                row = await cur.fetchone()
            repo_status = str(row[0]) if row else "failed"
        else:
            background_tasks.add_task(
                ingestion_service.run_github_job,
                repo_id,
                safe_url,
                safe_branch,
                chunk_sizes,
            )
        return IngestAcceptedResponse(
            repo_id=str(repo_id),
            name=repo_name,
            source_type="github",
            source_uri=safe_url,
            status=repo_status,
            chunk_sizes=chunk_sizes,
        )

    if settings.disable_local_ingestion:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local path repository ingestion is disabled in this deployment.",
        )

    try:
        resolved_dir = resolve_local_repo_path(
            payload.source_uri, settings.local_repos_root
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (ValueError, NotADirectoryError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    repo_name = (payload.name or "").strip() or resolved_dir.name or "local-repo"
    source_uri = str(resolved_dir)
    repo_id = await ingestion_service.create_repository(
        name=repo_name,
        source_type="local",
        source_uri=source_uri,
    )
    repo_status = "pending"
    if settings.run_jobs_inline:
        await ingestion_service.run_directory_job(
            repo_id,
            resolved_dir,
            chunk_sizes,
        )
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status FROM repositories WHERE id = %s",
                (repo_id,),
            )
            row = await cur.fetchone()
        repo_status = str(row[0]) if row else "failed"
    else:
        background_tasks.add_task(
            ingestion_service.run_directory_job,
            repo_id,
            resolved_dir,
            chunk_sizes,
        )
    return IngestAcceptedResponse(
        repo_id=str(repo_id),
        name=repo_name,
        source_type="local",
        source_uri=source_uri,
        status=repo_status,
        chunk_sizes=chunk_sizes,
    )


@router.post(
    "/upload",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=IngestAcceptedResponse,
    dependencies=[Depends(require_admin_key)],
)
async def upload_repository(
    request: Request,
    background_tasks: BackgroundTasks,
    name: Annotated[str | None, Form()] = None,
    chunk_sizes: Annotated[list[str] | None, Form()] = None,
    archive: Annotated[UploadFile | None, File()] = None,
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> IngestAcceptedResponse:
    """Safely accept a .zip archive or multi-file upload and queue async ingestion."""
    settings, db, ingestion_service = _get_state_deps(request)
    parsed_sizes = _parse_chunk_sizes_form(chunk_sizes)

    has_archive = archive is not None
    has_files = bool(files)
    if has_archive == has_files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either a .zip archive or uploaded files, not both or neither",
        )

    temp_dir = Path(await asyncio.to_thread(tempfile.mkdtemp, prefix="rag-upload-"))
    try:
        if has_archive and archive is not None:
            archive_name = archive.filename or "upload.zip"
            if not archive_name.lower().endswith(".zip"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded archive must be a .zip file",
                )
            raw_bytes = await _read_upload_with_limit(archive, settings.max_upload_bytes)
            await asyncio.to_thread(
                extract_zip_safely,
                raw_bytes,
                temp_dir,
                settings.max_upload_bytes,
                settings.max_upload_files,
            )
            default_name = Path(archive_name).stem or "uploaded-repo"
            source_uri = f"upload://{archive_name}"
        else:
            upload_list = files or []
            if len(upload_list) > settings.max_upload_files:
                raise UploadTooLargeError(
                    f"Upload exceeds maximum file count of {settings.max_upload_files}"
                )
            collected: list[tuple[str, bytes]] = []
            remaining_bytes = settings.max_upload_bytes
            for item in upload_list:
                item_name = item.filename or ""
                content = await _read_upload_with_limit(item, remaining_bytes)
                remaining_bytes -= len(content)
                collected.append((item_name, content))

            await asyncio.to_thread(
                save_uploaded_files_safely,
                collected,
                temp_dir,
                settings.max_upload_bytes,
                settings.max_upload_files,
            )
            default_name = "uploaded-files"
            source_uri = f"upload://files({len(collected)})"

        repo_name = (name or "").strip() or default_name
        repo_id = await ingestion_service.create_repository(
            name=repo_name,
            source_type="upload",
            source_uri=source_uri,
        )
    except UploadTooLargeError as exc:
        await asyncio.to_thread(_rmtree_ignore_errors, temp_dir)
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except (UnsafeArchiveError, zipfile.BadZipFile, ValueError) as exc:
        await asyncio.to_thread(_rmtree_ignore_errors, temp_dir)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except HTTPException:
        await asyncio.to_thread(_rmtree_ignore_errors, temp_dir)
        raise
    except Exception:
        await asyncio.to_thread(_rmtree_ignore_errors, temp_dir)
        raise

    repo_status = "pending"
    if settings.run_jobs_inline:
        await ingestion_service.run_directory_job(
            repo_id,
            temp_dir,
            parsed_sizes,
            cleanup_dir=temp_dir,
        )
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT status FROM repositories WHERE id = %s",
                (repo_id,),
            )
            row = await cur.fetchone()
        repo_status = str(row[0]) if row else "failed"
    else:
        background_tasks.add_task(
            ingestion_service.run_directory_job,
            repo_id,
            temp_dir,
            parsed_sizes,
            cleanup_dir=temp_dir,
        )
    return IngestAcceptedResponse(
        repo_id=str(repo_id),
        name=repo_name,
        source_type="upload",
        source_uri=source_uri,
        status=repo_status,
        chunk_sizes=parsed_sizes,
    )


@router.get("", response_model=list[RepositorySummary])
async def list_repositories(request: Request) -> list[RepositorySummary]:
    """List all repositories ordered by creation timestamp descending."""
    _, db, _ = _get_state_deps(request)
    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT id, name, source_type, source_uri, branch, commit_sha,
                   embedding_model, embedding_dim, status, error_message,
                   file_count, chunk_count, created_at, updated_at
            FROM repositories
            ORDER BY created_at DESC
            """
        )
        rows = await cur.fetchall()
    return [_row_to_summary(row) for row in rows]


@router.get("/{repo_id}", response_model=RepositoryDetail)
async def get_repository(repo_id: UUID, request: Request) -> RepositoryDetail:
    """Return repository metadata, indexed chunk size configs, and file tree."""
    _, db, _ = _get_state_deps(request)
    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT id, name, source_type, source_uri, branch, commit_sha,
                   embedding_model, embedding_dim, status, error_message,
                   file_count, chunk_count, created_at, updated_at
            FROM repositories
            WHERE id = %s
            """,
            (repo_id,),
        )
        repo_row = await cur.fetchone()
        if repo_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Repository not found: {repo_id}",
            )

        await cur.execute(
            """
            SELECT file_path, language, line_count, content_hash
            FROM documents
            WHERE repo_id = %s
            ORDER BY file_path ASC
            """,
            (repo_id,),
        )
        doc_rows = await cur.fetchall()

        await cur.execute(
            """
            SELECT chunk_size_config
            FROM corpus_stats
            WHERE repo_id = %s
            ORDER BY chunk_size_config ASC
            """,
            (repo_id,),
        )
        size_rows = await cur.fetchall()

    summary = _row_to_summary(repo_row)
    return RepositoryDetail(
        **summary.model_dump(),
        chunk_sizes=[int(row[0]) for row in size_rows],
        files=[
            DocumentFileInfo(
                file_path=row[0],
                language=row[1],
                line_count=row[2],
                content_hash=row[3],
            )
            for row in doc_rows
        ],
    )


@router.delete(
    "/{repo_id}",
    response_model=DeleteRepositoryResponse,
    dependencies=[Depends(require_admin_key)],
)
async def delete_repository(
    repo_id: UUID, request: Request
) -> DeleteRepositoryResponse:
    """Cascade delete a repository along with its documents, chunks, and stats."""
    _, db, _ = _get_state_deps(request)
    async with db.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            "DELETE FROM repositories WHERE id = %s RETURNING id",
            (repo_id,),
        )
        deleted = await cur.fetchone()
    if deleted is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Repository not found: {repo_id}",
        )
    return DeleteRepositoryResponse(deleted=True, repo_id=str(repo_id))


@router.get("/{repo_id}/file", response_model=FileContentResponse)
async def get_repository_file(
    repo_id: UUID,
    request: Request,
    path: str = Query(..., min_length=1),
) -> FileContentResponse:
    """Return full raw content and line count for an indexed file."""
    try:
        safe_path = validate_archive_relative_path(path).as_posix()
    except UnsafeArchiveError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    _, db, _ = _get_state_deps(request)
    async with db.pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT file_path, language, line_count, content_hash, raw_content
            FROM documents
            WHERE repo_id = %s AND file_path = %s
            """,
            (repo_id, safe_path),
        )
        row = await cur.fetchone()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"File not found: {safe_path}",
        )
    return FileContentResponse(
        repo_id=str(repo_id),
        file_path=row[0],
        language=row[1],
        line_count=row[2],
        content_hash=row[3],
        raw_content=row[4],
    )
