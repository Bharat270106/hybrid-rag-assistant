import hashlib
import io
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlparse

import httpx

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".next",
        ".tox",
        ".eggs",
        "coverage",
        "target",
    }
)

IGNORED_FILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "Cargo.lock",
        "uv.lock",
        "composer.lock",
        "Gemfile.lock",
    }
)

LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".md": "markdown",
    ".markdown": "markdown",
    ".mdx": "markdown",
    ".txt": "text",
    ".rst": "rst",
    ".sql": "sql",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "shell",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".css": "css",
    ".html": "html",
    ".xml": "xml",
    ".graphql": "graphql",
    ".proto": "proto",
}

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(LANGUAGE_BY_EXTENSION.keys())

DEFAULT_MAX_FILE_BYTES = 2_000_000
_EXTRACT_CHUNK_BYTES = 65_536
_ALLOWED_GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_INVALID_BRANCH_CHARS = set(" ~^:?*[\\")


class UnsafeArchiveError(ValueError):
    """Raised when an archive or uploaded file path is unsafe or invalid."""


class UploadTooLargeError(ValueError):
    """Raised when uploaded or extracted content exceeds configured size or file limits."""


@dataclass(frozen=True, slots=True)
class LoadedFile:
    """UTF-8 source or documentation file loaded from a repository directory."""

    file_path: str
    language: str
    content_hash: str
    line_count: int
    raw_content: str


def _is_binary(raw_bytes: bytes) -> bool:
    if b"\x00" in raw_bytes:
        return True
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def validate_archive_relative_path(raw_path: str) -> PurePosixPath:
    """Validate and normalize a relative POSIX path from an archive, upload, or query."""
    if not raw_path or "\x00" in raw_path:
        raise UnsafeArchiveError(f"Unsafe path: {raw_path!r}")

    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("/") or _WINDOWS_DRIVE_RE.match(normalized):
        raise UnsafeArchiveError(f"Unsafe path: {raw_path!r}")

    parts: list[str] = []
    for part in normalized.split("/"):
        if part == "..":
            raise UnsafeArchiveError(f"Unsafe path: {raw_path!r}")
        if part in {"", "."}:
            continue
        parts.append(part)

    if not parts:
        raise UnsafeArchiveError(f"Unsafe path: {raw_path!r}")
    return PurePosixPath(*parts)


def resolve_local_repo_path(source_uri: str, local_repos_root: str) -> Path:
    """Resolve a local repository path and verify it stays within local_repos_root."""
    cleaned = source_uri.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValueError("Local repository path must not be empty")

    root = Path(local_repos_root).resolve()
    raw = Path(cleaned)
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()

    if not candidate.is_relative_to(root):
        raise ValueError(f"Local repository path must be within {root}")
    if not candidate.exists():
        raise FileNotFoundError(f"Local repository directory not found: {cleaned}")
    if not candidate.is_dir():
        raise NotADirectoryError(f"Local repository path is not a directory: {cleaned}")
    return candidate


def validate_github_url(url: str) -> str:
    """Validate that url is a safe public HTTPS GitHub repository URL."""
    cleaned = url.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or any(ch.isspace() or ord(ch) < 32 for ch in cleaned)
    ):
        raise ValueError(f"Invalid GitHub repository URL: {url!r}")

    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise ValueError("GitHub repository URL must use https://")
    if parsed.username or parsed.password:
        raise ValueError("GitHub repository URL must not contain credentials")
    if (parsed.hostname or "").lower() not in _ALLOWED_GITHUB_HOSTS:
        raise ValueError("Only github.com HTTPS URLs are supported")

    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError("GitHub repository URL must not include query or fragment")
    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) < 2:
        raise ValueError("GitHub URL must include owner and repository name")
    return cleaned


def validate_git_branch(branch: str | None) -> str | None:
    """Validate an optional git branch/ref name to avoid option injection."""
    if branch is None:
        return None
    cleaned = branch.strip()
    if not cleaned:
        return None
    if (
        cleaned.startswith("-")
        or ".." in cleaned
        or any(ord(ch) < 32 or ch in _INVALID_BRANCH_CHARS for ch in cleaned)
    ):
        raise ValueError(f"Invalid git branch name: {branch!r}")
    return cleaned


_GITHUB_ZIPBALL_ALLOWED_SUFFIXES = (".github.com", ".githubusercontent.com")
_GITHUB_ZIPBALL_ALLOWED_HOSTS = frozenset(
    {"github.com", "api.github.com", "codeload.github.com"}
)
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def _is_allowed_github_download_host(hostname: str | None) -> bool:
    host = (hostname or "").lower()
    if host in _GITHUB_ZIPBALL_ALLOWED_HOSTS:
        return True
    return any(host.endswith(suffix) for suffix in _GITHUB_ZIPBALL_ALLOWED_SUFFIXES)


def parse_github_owner_repo(url: str) -> tuple[str, str]:
    """Extract normalized (owner, repo) from a validated GitHub HTTPS URL."""
    safe_url = validate_github_url(url)
    path_parts = [part for part in urlparse(safe_url).path.split("/") if part]
    owner = path_parts[0]
    repo = path_parts[1]
    repo = repo.removesuffix(".git")
    if not owner or not repo:
        raise ValueError("GitHub URL must include owner and repository name")
    return owner, repo


def download_github_zipball(
    url: str,
    branch: str | None,
    dest: Path,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    max_files: int = 5000,
    transport: httpx.BaseTransport | None = None,
) -> str | None:
    """Download and safely extract a public GitHub repository zipball without git CLI."""
    owner, repo = parse_github_owner_repo(url)
    safe_branch = validate_git_branch(branch)

    zip_url = f"https://api.github.com/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/zipball"
    if safe_branch is not None:
        zip_url = f"{zip_url}/{quote(safe_branch, safe='/')}"

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "hybrid-rag-assistant",
    }

    raw_bytes = b""
    current_url = zip_url
    with httpx.Client(
        timeout=60.0,
        follow_redirects=False,
        transport=transport,
    ) as client:
        for _ in range(6):
            parsed_cur = urlparse(current_url)
            if parsed_cur.scheme != "https" or not _is_allowed_github_download_host(
                parsed_cur.hostname
            ):
                raise RuntimeError(
                    f"Refused non-GitHub redirect target: {parsed_cur.hostname or current_url}"
                )
            with client.stream("GET", current_url, headers=headers) as response:
                if response.is_redirect:
                    location = response.headers.get("location")
                    if not location:
                        raise RuntimeError("GitHub zipball redirect missing Location header")
                    current_url = location
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"GitHub zipball download failed with HTTP {response.status_code}"
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_bytes(65_536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise UploadTooLargeError(
                            f"Repository archive exceeds maximum size of {max_bytes} bytes"
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
                break
        else:
            raise RuntimeError("Exceeded maximum redirects while downloading GitHub zipball")

    commit_sha: str | None = None
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        comment_text = zf.comment.decode("ascii", errors="ignore").strip().lower()
        if _SHA40_RE.match(comment_text):
            commit_sha = comment_text

    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rag-zip-stage-") as stage_dir:
        stage_path = Path(stage_dir)
        extract_zip_safely(
            raw_bytes,
            stage_path,
            max_bytes=max_bytes,
            max_files=max_files,
        )
        entries = list(stage_path.iterdir())
        source_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else stage_path
        if commit_sha is None and source_root != stage_path:
            maybe_sha = source_root.name.rsplit("-", 1)[-1].lower()
            if re.fullmatch(r"[0-9a-f]{7,40}", maybe_sha):
                commit_sha = maybe_sha
        for child in source_root.iterdir():
            shutil.move(str(child), str(dest_resolved / child.name))

    return commit_sha


def clone_github_repo(url: str, branch: str | None, dest: Path) -> str:
    """Shallow-clone a public GitHub repository into dest and return its HEAD commit SHA."""
    safe_url = validate_github_url(url)
    safe_branch = validate_git_branch(branch)

    cmd = ["git", "clone", "--depth", "1"]
    if safe_branch is not None:
        cmd.extend(["--branch", safe_branch])
    cmd.extend(["--", safe_url, str(dest)])

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=env,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or "unknown git error"
        raise RuntimeError(f"git clone failed: {detail}")

    sha_proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
        env=env,
    )
    if sha_proc.returncode != 0:
        detail = sha_proc.stderr.strip() or sha_proc.stdout.strip() or "rev-parse failed"
        raise RuntimeError(f"Failed to read commit SHA: {detail}")
    return sha_proc.stdout.strip()


def load_local_directory(
    root: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> list[LoadedFile]:
    """Walk root and load allowed non-binary UTF-8 source/doc files deterministically."""
    if not root.exists():
        raise FileNotFoundError(f"Directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {root}")

    root_resolved = root.resolve()
    loaded: list[LoadedFile] = []

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        current_dir = Path(dirpath)

        for filename in sorted(filenames):
            if filename in IGNORED_FILES:
                continue

            entry = current_dir / filename
            if entry.is_symlink():
                continue

            suffix = entry.suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                continue

            resolved = entry.resolve()
            if not resolved.is_relative_to(root_resolved) or not resolved.is_file():
                continue

            if resolved.stat().st_size > max_file_bytes:
                continue

            raw_bytes = resolved.read_bytes()
            if _is_binary(raw_bytes):
                continue

            raw_content = raw_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            rel_path = resolved.relative_to(root_resolved).as_posix()
            loaded.append(
                LoadedFile(
                    file_path=rel_path,
                    language=LANGUAGE_BY_EXTENSION[suffix],
                    content_hash=hashlib.sha256(raw_bytes).hexdigest(),
                    line_count=len(raw_content.splitlines()),
                    raw_content=raw_content,
                )
            )

    return loaded


def extract_zip_safely(
    zip_bytes: bytes,
    dest: Path,
    max_bytes: int,
    max_files: int,
) -> Path:
    """Safely extract a zip archive into dest with zip-slip, symlink, size, and count guards."""
    if max_bytes <= 0 or max_files <= 0:
        raise ValueError("max_bytes and max_files must be positive integers")
    if len(zip_bytes) > max_bytes:
        raise UploadTooLargeError(
            f"Archive size ({len(zip_bytes)} bytes) exceeds limit of {max_bytes} bytes"
        )

    dest_resolved = dest.resolve()

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            entries_to_extract: list[tuple[zipfile.ZipInfo, Path]] = []
            file_count = 0
            declared_total = 0

            for info in zf.infolist():
                mode = info.external_attr >> 16
                file_type = stat.S_IFMT(mode)
                if stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise UnsafeArchiveError(
                        f"Unsafe path (unsupported entry type): {info.filename!r}"
                    )

                normalized_raw = info.filename.replace("\\", "/")
                if info.is_dir() and normalized_raw in {".", "./"}:
                    continue

                rel_path = validate_archive_relative_path(info.filename)
                if info.is_dir():
                    continue

                file_count += 1
                if file_count > max_files:
                    raise UploadTooLargeError(
                        f"Archive exceeds maximum file count of {max_files}"
                    )

                if info.file_size < 0:
                    raise UnsafeArchiveError(
                        f"Unsafe path (negative size): {info.filename!r}"
                    )
                declared_total += info.file_size
                if declared_total > max_bytes:
                    raise UploadTooLargeError(
                        f"Archive exceeds maximum extracted size of {max_bytes} bytes"
                    )

                target = (dest_resolved / rel_path.as_posix()).resolve()
                if not target.is_relative_to(dest_resolved) or target == dest_resolved:
                    raise UnsafeArchiveError(f"Unsafe path: {info.filename!r}")

                entries_to_extract.append((info, target))

            dest_resolved.mkdir(parents=True, exist_ok=True)
            written_files: list[Path] = []
            actual_total = 0

            try:
                for info, target in entries_to_extract:
                    if target.exists() and target.is_dir():
                        raise UnsafeArchiveError(
                            f"Unsafe path (directory conflict): {info.filename!r}"
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, target.open("wb") as out:
                        written_files.append(target)
                        while chunk := src.read(_EXTRACT_CHUNK_BYTES):
                            actual_total += len(chunk)
                            if actual_total > max_bytes:
                                raise UploadTooLargeError(
                                    f"Archive exceeds maximum extracted size of {max_bytes} bytes"
                                )
                            out.write(chunk)
            except (FileExistsError, NotADirectoryError) as exc:
                for path in written_files:
                    path.unlink(missing_ok=True)
                raise UnsafeArchiveError(f"Unsafe path (file/directory conflict): {exc}") from exc
            except Exception:
                for path in written_files:
                    path.unlink(missing_ok=True)
                raise
    except zipfile.BadZipFile as exc:
        raise UnsafeArchiveError(f"Invalid zip archive: {exc}") from exc

    return dest_resolved


def save_uploaded_files_safely(
    files: Sequence[tuple[str, bytes]],
    dest: Path,
    max_bytes: int,
    max_files: int,
) -> Path:
    """Safely write uploaded (relative_path, content) pairs into dest with path and limit guards."""
    if max_bytes <= 0 or max_files <= 0:
        raise ValueError("max_bytes and max_files must be positive integers")
    if len(files) > max_files:
        raise UploadTooLargeError(
            f"Upload exceeds maximum file count of {max_files}"
        )

    dest_resolved = dest.resolve()
    validated: list[tuple[Path, bytes]] = []
    total_bytes = 0

    for raw_name, content in files:
        rel_path = validate_archive_relative_path(raw_name)
        total_bytes += len(content)
        if total_bytes > max_bytes:
            raise UploadTooLargeError(
                f"Upload exceeds maximum total size of {max_bytes} bytes"
            )
        target = (dest_resolved / rel_path.as_posix()).resolve()
        if not target.is_relative_to(dest_resolved) or target == dest_resolved:
            raise UnsafeArchiveError(f"Unsafe path: {raw_name!r}")
        validated.append((target, content))

    dest_resolved.mkdir(parents=True, exist_ok=True)
    for target, content in validated:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    return dest_resolved
