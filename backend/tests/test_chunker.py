import pytest

from app.ingestion.chunker import (
    ChunkRecord,
    _split_lines_window,
    chunk_file,
    estimate_tokens,
)


def _assert_exact_line_mapping(src: str, chunks: list[ChunkRecord]) -> None:
    lines = src.splitlines()
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.start_line >= 1
        assert chunk.end_line >= chunk.start_line
        assert chunk.end_line <= len(lines)
        assert chunk.content.strip() != ""
        assert chunk.token_count == estimate_tokens(chunk.content)
        assert chunk.token_count > 0
        assert (
            lines[chunk.start_line - 1 : chunk.end_line] == chunk.content.splitlines()
        )


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("   \n\t ") == 0
    assert estimate_tokens("x") == 1
    assert estimate_tokens("def foo(x: int) -> int:") > 1


def test_python_ast_chunker_preserves_decorators_and_exact_lines() -> None:
    src = (
        "# header\nimport os\n\n@decorator\ndef foo(x: int) -> int:\n    return x + 1\n"
    )
    chunks = chunk_file("pkg/mod.py", src, chunk_size=512)
    foo_chunk = next(c for c in chunks if c.symbol_name == "foo")
    assert foo_chunk.start_line == 4
    assert foo_chunk.end_line == 6
    assert (
        src.splitlines()[foo_chunk.start_line - 1 : foo_chunk.end_line]
        == foo_chunk.content.splitlines()
    )
    _assert_exact_line_mapping(src, chunks)


def test_python_ast_chunker_handles_small_and_oversized_classes_and_async() -> None:
    src = (
        "class Small:\n"
        "    def ping(self) -> str:\n"
        "        return 'pong'\n\n"
        "class BigService:\n"
        '    """Service docstring."""\n'
        "    DEFAULT_LIMIT = 10\n\n"
        "    @staticmethod\n"
        "    def sync_op(a: int) -> int:\n"
        "        total = a + 1\n"
        "        return total\n\n"
        "    @classmethod\n"
        "    async def async_op(cls, items: list[str]) -> int:\n"
        "        count = 0\n"
        "        for item in items:\n"
        "            if item:\n"
        "                count += 1\n"
        "        return count\n"
    )
    # Chunk size large enough for Small and each individual method, smaller than BigService total.
    chunks = chunk_file("pkg/service.py", src, chunk_size=55)
    symbols = [c.symbol_name for c in chunks]
    assert "Small" in symbols
    assert "BigService.sync_op" in symbols
    assert "BigService.async_op" in symbols

    sync_chunk = next(c for c in chunks if c.symbol_name == "BigService.sync_op")
    assert sync_chunk.content.startswith("    @staticmethod")
    _assert_exact_line_mapping(src, chunks)


def test_python_oversized_function_splits_on_line_boundaries() -> None:
    body_lines = "\n".join(f"    val_{i} = {i} * 2" for i in range(40))
    src = f"def huge_func() -> int:\n{body_lines}\n    return val_39\n"
    chunks = chunk_file("pkg/huge.py", src, chunk_size=60, overlap_ratio=0.15)
    assert len(chunks) > 1
    assert all(c.symbol_name == "huge_func" for c in chunks)
    _assert_exact_line_mapping(src, chunks)


def test_python_syntax_error_falls_back_to_line_window() -> None:
    bad_src = "def broken(:\n    pass\n" * 20
    chunks = chunk_file("pkg/broken.py", bad_src, chunk_size=64)
    assert len(chunks) >= 1
    assert chunks[0].start_line == 1
    assert all(c.symbol_name is None for c in chunks)
    _assert_exact_line_mapping(bad_src, chunks)


def test_python_module_without_defs_groups_cleanly() -> None:
    src = "# module config\nDEBUG = True\nPORT = 8080\n"
    chunks = chunk_file("pkg/settings.py", src, chunk_size=512)
    assert len(chunks) == 1
    assert chunks[0].symbol_name is None
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 3
    _assert_exact_line_mapping(src, chunks)


def test_markdown_chunker_keeps_heading_breadcrumb_and_code_fence() -> None:
    md = "# Guide\nIntro\n\n## Retrieval\n```python\n# not a heading\nx = 1\n```\n"
    chunks = chunk_file("docs/guide.md", md, chunk_size=512)
    ret = next(c for c in chunks if c.symbol_name == "Guide > Retrieval")
    assert "# not a heading" in ret.content
    assert ret.start_line == 4
    assert ret.end_line == 8

    guide = next(c for c in chunks if c.symbol_name == "Guide")
    assert guide.start_line == 1
    assert guide.end_line == 2
    _assert_exact_line_mapping(md, chunks)


def test_markdown_heading_stack_preamble_tilde_fence_and_oversized_section() -> None:
    long_bullets = "\n".join(
        f"- bullet item number {i} with extra words" for i in range(25)
    )
    md = (
        "Preamble text\n\n"
        "# Top\n"
        "## Child A\n"
        "### Deep\n"
        "#### Ignored Level 4\n"
        "~~~bash\n"
        "# comment inside tilde fence\n"
        "echo hi\n"
        "~~~\n"
        "## Child B\n"
        f"{long_bullets}\n"
        "# Second Top\n"
        "End\n"
    )
    chunks = chunk_file("README.md", md, chunk_size=80, overlap_ratio=0.15)
    symbols = [c.symbol_name for c in chunks]
    assert symbols[0] is None
    assert "Top > Child A > Deep" in symbols
    assert "Top > Child B" in symbols
    assert "Second Top" in symbols
    assert symbols.count("Top > Child B") > 1
    deep = next(c for c in chunks if c.symbol_name == "Top > Child A > Deep")
    assert "# comment inside tilde fence" in deep.content
    assert "#### Ignored Level 4" in deep.content
    _assert_exact_line_mapping(md, chunks)


def test_generic_file_and_oversized_single_line() -> None:
    long_line = "token_" + ("x" * 300)
    src = "\n".join(
        [f"line {i}: value = {i}" for i in range(1, 20)] + [long_line, "tail = 1"]
    )
    chunks = chunk_file("web/app.ts", src, chunk_size=50, overlap_ratio=0.2)
    assert len(chunks) > 2
    assert any(long_line in c.content for c in chunks)
    assert chunks[-1].content.endswith("tail = 1")
    _assert_exact_line_mapping(src, chunks)


@pytest.mark.parametrize("path", ["pkg/empty.py", "docs/empty.md", "notes.txt"])
@pytest.mark.parametrize("content", ["", "   \n\n\t  \n"])
def test_empty_and_whitespace_files_return_empty_list(path: str, content: str) -> None:
    assert chunk_file(path, content, chunk_size=256) == []


def test_chunk_file_validates_arguments() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_file("a.py", "x = 1\n", chunk_size=0)
    with pytest.raises(ValueError, match="overlap_ratio"):
        chunk_file("a.py", "x = 1\n", chunk_size=64, overlap_ratio=1.0)
    with pytest.raises(ValueError, match="overlap_ratio"):
        chunk_file("a.py", "x = 1\n", chunk_size=64, overlap_ratio=-0.1)


def test_crlf_and_unclosed_fence_and_split_lines_window_base_line() -> None:
    crlf_py = "@dec\r\ndef fn() -> int:\r\n    return 1\r\n"
    py_chunks = chunk_file("win.py", crlf_py, chunk_size=256)
    assert len(py_chunks) == 1
    assert py_chunks[0].symbol_name == "fn"
    _assert_exact_line_mapping(crlf_py, py_chunks)

    unclosed_md = "# Sec\n```python\n# not heading\nx = 1\n"
    md_chunks = chunk_file("unclosed.md", unclosed_md, chunk_size=256)
    assert len(md_chunks) == 1
    assert md_chunks[0].symbol_name == "Sec"
    _assert_exact_line_mapping(unclosed_md, md_chunks)

    window_chunks = _split_lines_window(
        ["", "alpha", "beta", ""], base_line=10, symbol_name="blk", chunk_size=256
    )
    assert len(window_chunks) == 1
    assert window_chunks[0].start_line == 11
    assert window_chunks[0].end_line == 12
    assert window_chunks[0].symbol_name == "blk"
