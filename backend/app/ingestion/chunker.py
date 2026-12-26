import ast
import re
from dataclasses import dataclass, replace
from pathlib import Path

_PYTHON_EXTENSIONS = {".py", ".pyi"}
_MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdx"}

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,3})(?:\s+(.*?))?\s*$")
_TRAILING_HASHES_RE = re.compile(r"(?:^|\s)#+$")

type AstDefNode = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """Single source chunk with exact 1-based line coordinates."""

    chunk_index: int
    symbol_name: str | None
    start_line: int
    end_line: int
    content: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Estimate token count using a ~4-characters-per-token heuristic."""
    if not text or not text.strip():
        return 0
    return (len(text) + 3) // 4


def _chars_to_tokens(char_count: int) -> int:
    return (char_count + 3) // 4 if char_count > 0 else 0


def _emit_trimmed_chunk(
    lines: list[str],
    start_idx: int,
    end_idx: int,
    base_line: int,
    symbol_name: str | None,
) -> ChunkRecord | None:
    """Trim leading and trailing blank lines while keeping exact 1-based line bounds."""
    t_start = start_idx
    t_end = end_idx
    while t_start < t_end and not lines[t_start].strip():
        t_start += 1
    while t_end > t_start and not lines[t_end - 1].strip():
        t_end -= 1
    if t_start >= t_end:
        return None
    chunk_text = "\n".join(lines[t_start:t_end])
    return ChunkRecord(
        chunk_index=0,
        symbol_name=symbol_name,
        start_line=base_line + t_start,
        end_line=base_line + t_end - 1,
        content=chunk_text,
        token_count=estimate_tokens(chunk_text),
    )


def _split_lines_window(
    lines: list[str],
    base_line: int,
    symbol_name: str | None,
    chunk_size: int,
    overlap_ratio: float = 0.15,
) -> list[ChunkRecord]:
    """Split lines into token-bounded chunks preserving exact 1-based line slices."""
    n = len(lines)
    if n == 0:
        return []

    chunks: list[ChunkRecord] = []
    overlap_tokens = int(chunk_size * overlap_ratio)
    start_idx = 0
    prev_end = 0

    while start_idx < n:
        while start_idx < n and not lines[start_idx].strip():
            start_idx += 1
        if start_idx >= n:
            break

        end_idx = start_idx
        char_count = 0
        while end_idx < n:
            added = len(lines[end_idx]) + (1 if end_idx > start_idx else 0)
            next_chars = char_count + added
            if end_idx > start_idx and _chars_to_tokens(next_chars) > chunk_size:
                break
            char_count = next_chars
            end_idx += 1

        # Avoid re-emitting a strict subset of the previous window when hitting an oversized line.
        if end_idx <= prev_end:
            start_idx = prev_end
            continue

        record = _emit_trimmed_chunk(lines, start_idx, end_idx, base_line, symbol_name)
        if record is not None:
            chunks.append(record)
        prev_end = end_idx

        if end_idx >= n:
            break

        if overlap_tokens <= 0:
            start_idx = end_idx
            continue

        overlap_start = end_idx
        overlap_chars = 0
        for k in range(end_idx - 1, start_idx, -1):
            added = len(lines[k]) + (1 if overlap_start < end_idx else 0)
            next_overlap_chars = overlap_chars + added
            if _chars_to_tokens(next_overlap_chars) > overlap_tokens:
                break
            overlap_chars = next_overlap_chars
            overlap_start = k

        start_idx = overlap_start

    return chunks


def _ast_node_span(node: AstDefNode) -> tuple[int, int]:
    """Return 1-based inclusive (start_line, end_line) including decorators."""
    decorator_lines = [d.lineno for d in node.decorator_list]
    start_line = min(decorator_lines) if decorator_lines else node.lineno
    end_line = node.end_lineno or node.lineno
    return start_line, max(start_line, end_line)


def _def_children(body: list[ast.stmt]) -> list[AstDefNode]:
    defs = [
        stmt
        for stmt in body
        if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    defs.sort(key=lambda node: _ast_node_span(node)[0])
    return defs


def _chunk_python_nodes(
    lines: list[str],
    nodes: list[AstDefNode],
    range_start: int,
    range_end: int,
    prefix: str | None,
    chunk_size: int,
    overlap_ratio: float,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    cursor = range_start

    for node in nodes:
        n_start, n_end = _ast_node_span(node)
        if n_start > cursor:
            gap_lines = lines[cursor - 1 : n_start - 1]
            chunks.extend(
                _split_lines_window(
                    gap_lines, cursor, prefix, chunk_size, overlap_ratio
                )
            )

        symbol = f"{prefix}.{node.name}" if prefix else node.name
        node_lines = lines[n_start - 1 : n_end]
        whole_node = _emit_trimmed_chunk(
            node_lines, 0, len(node_lines), n_start, symbol
        )

        if whole_node is not None and whole_node.token_count <= chunk_size:
            chunks.append(whole_node)
        elif isinstance(node, ast.ClassDef):
            child_defs = _def_children(node.body)
            if child_defs:
                chunks.extend(
                    _chunk_python_nodes(
                        lines,
                        child_defs,
                        n_start,
                        n_end,
                        symbol,
                        chunk_size,
                        overlap_ratio,
                    )
                )
            else:
                chunks.extend(
                    _split_lines_window(
                        node_lines, n_start, symbol, chunk_size, overlap_ratio
                    )
                )
        else:
            chunks.extend(
                _split_lines_window(
                    node_lines, n_start, symbol, chunk_size, overlap_ratio
                )
            )

        cursor = max(cursor, n_end + 1)

    if cursor <= range_end:
        tail_lines = lines[cursor - 1 : range_end]
        chunks.extend(
            _split_lines_window(tail_lines, cursor, prefix, chunk_size, overlap_ratio)
        )

    return chunks


def _chunk_python(
    lines: list[str],
    content: str,
    chunk_size: int,
    overlap_ratio: float,
) -> list[ChunkRecord]:
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        return _split_lines_window(lines, 1, None, chunk_size, overlap_ratio)

    top_defs = _def_children(tree.body)
    if not top_defs:
        return _split_lines_window(lines, 1, None, chunk_size, overlap_ratio)

    return _chunk_python_nodes(
        lines, top_defs, 1, len(lines), None, chunk_size, overlap_ratio
    )


def _clean_heading_title(raw_title: str) -> str:
    cleaned = _TRAILING_HASHES_RE.sub("", raw_title.strip()).strip()
    return cleaned


def _is_fence_close(line: str, fence_char: str, fence_len: int) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3:
        return False
    tail = stripped.rstrip()
    return len(tail) >= fence_len and set(tail) == {fence_char}


def _chunk_markdown(
    lines: list[str],
    chunk_size: int,
    overlap_ratio: float,
) -> list[ChunkRecord]:
    chunks: list[ChunkRecord] = []
    heading_stack: list[tuple[int, str]] = []
    sec_start_idx = 0
    sec_symbol: str | None = None
    fence_char: str | None = None
    fence_len = 0

    for idx, line in enumerate(lines):
        if fence_char is not None:
            if _is_fence_close(line, fence_char, fence_len):
                fence_char = None
                fence_len = 0
            continue

        fence_match = _FENCE_OPEN_RE.match(line)
        if fence_match:
            marker, info = fence_match.group(1), fence_match.group(2)
            if marker[0] == "~" or "`" not in info:
                fence_char = marker[0]
                fence_len = len(marker)
                continue

        heading_match = _HEADING_RE.match(line)
        if heading_match:
            if idx > sec_start_idx:
                chunks.extend(
                    _split_lines_window(
                        lines[sec_start_idx:idx],
                        sec_start_idx + 1,
                        sec_symbol,
                        chunk_size,
                        overlap_ratio,
                    )
                )

            level = len(heading_match.group(1))
            title = _clean_heading_title(heading_match.group(2) or "")
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if title:
                heading_stack.append((level, title))
            sec_symbol = (
                " > ".join(text for _, text in heading_stack) if heading_stack else None
            )
            sec_start_idx = idx

    if sec_start_idx < len(lines):
        chunks.extend(
            _split_lines_window(
                lines[sec_start_idx:],
                sec_start_idx + 1,
                sec_symbol,
                chunk_size,
                overlap_ratio,
            )
        )

    return chunks


def chunk_file(
    file_path: str,
    content: str,
    chunk_size: int,
    overlap_ratio: float = 0.15,
) -> list[ChunkRecord]:
    """Split a source or documentation file into chunks with exact 1-based line ranges."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0.0, 1.0)")

    if not content or not content.strip():
        return []

    lines = content.splitlines()
    suffix = Path(file_path).suffix.lower()

    if suffix in _PYTHON_EXTENSIONS:
        raw_chunks = _chunk_python(lines, content, chunk_size, overlap_ratio)
    elif suffix in _MARKDOWN_EXTENSIONS:
        raw_chunks = _chunk_markdown(lines, chunk_size, overlap_ratio)
    else:
        raw_chunks = _split_lines_window(lines, 1, None, chunk_size, overlap_ratio)

    return [replace(chunk, chunk_index=idx) for idx, chunk in enumerate(raw_chunks)]
