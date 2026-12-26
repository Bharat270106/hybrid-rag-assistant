import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.ingestion.chunker import chunk_file
from app.ingestion.loader import ALLOWED_EXTENSIONS, load_local_directory

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "eval"
CORPUS_DIR = EVAL_DIR / "corpus"
DATASET_PATH = EVAL_DIR / "dataset.jsonl"

EXPECTED_CATEGORIES = frozenset(
    {
        "exact_symbol",
        "config_param",
        "error_handling",
        "cross_file_flow",
        "conceptual_docs",
    }
)

EXPECTED_CORPUS_FILES = frozenset(
    {
        "src/taskflow/config.py",
        "src/taskflow/auth.py",
        "src/taskflow/rate_limiter.py",
        "src/taskflow/cache.py",
        "src/taskflow/queue.py",
        "src/taskflow/worker.py",
        "src/taskflow/webhooks.py",
        "src/taskflow/retry.py",
        "src/taskflow/db/schema.sql",
        "src/taskflow/db/queries.py",
        "src/taskflow/api/jobs.py",
        "src/taskflow/api/health.py",
        "docs/architecture.md",
        "docs/retrieval_and_caching.md",
        "docs/security.md",
        "docs/runbook.md",
        "docs/configuration.md",
        "README.md",
    }
)

REQUIRED_ROW_KEYS = frozenset(
    {
        "id",
        "question",
        "category",
        "expected_spans",
        "reference_answer",
        "required_keywords",
    }
)


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records from the evaluation dataset file."""
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        assert isinstance(parsed, dict), f"Line {line_no} is not a JSON object"
        rows.append(parsed)
    return rows


def test_corpus_has_expected_18_files_and_chunks_cleanly() -> None:
    assert CORPUS_DIR.is_dir(), f"Missing corpus directory: {CORPUS_DIR}"
    actual_files = {
        path.relative_to(CORPUS_DIR).as_posix()
        for path in CORPUS_DIR.rglob("*")
        if path.is_file()
    }
    assert len(actual_files) == 18
    assert actual_files == EXPECTED_CORPUS_FILES

    loaded = load_local_directory(CORPUS_DIR)
    assert {item.file_path for item in loaded} == EXPECTED_CORPUS_FILES

    totals_by_size: dict[int, int] = {}
    for chunk_size in (256, 512, 1024):
        total_chunks = 0
        for item in loaded:
            suffix = Path(item.file_path).suffix.lower()
            assert suffix in ALLOWED_EXTENSIONS, f"Unsupported extension: {item.file_path}"
            if suffix == ".py" and chunk_size == 256:
                ast.parse(item.raw_content, filename=item.file_path)

            chunks = chunk_file(item.file_path, item.raw_content, chunk_size=chunk_size)
            assert chunks, f"No chunks produced for {item.file_path} at chunk_size={chunk_size}"
            total_chunks += len(chunks)
            for idx, chunk in enumerate(chunks):
                assert chunk.chunk_index == idx
                assert 1 <= chunk.start_line <= chunk.end_line <= item.line_count
                assert chunk.content.strip()
        totals_by_size[chunk_size] = total_chunks

    assert totals_by_size[256] > totals_by_size[512] > totals_by_size[1024], (
        f"Expected strictly fewer chunks for larger chunk sizes, got {totals_by_size}"
    )


def test_eval_dataset_has_40_valid_ground_truth_pairs() -> None:
    assert DATASET_PATH.is_file(), f"Missing dataset file: {DATASET_PATH}"
    rows = load_eval_dataset(DATASET_PATH)
    assert len(rows) == 40

    ids = [row["id"] for row in rows]
    assert ids == [f"q{i:02d}" for i in range(1, 41)]
    assert len({row["question"] for row in rows}) == 40

    counts = Counter(row["category"] for row in rows)
    assert set(counts.keys()) == EXPECTED_CATEGORIES
    for category in EXPECTED_CATEGORIES:
        assert counts[category] == 8, f"Expected 8 questions for {category}, got {counts[category]}"

    for row in rows:
        assert set(row.keys()) == REQUIRED_ROW_KEYS, f"Unexpected keys in {row.get('id')}"
        assert isinstance(row["question"], str) and row["question"].strip()
        assert isinstance(row["reference_answer"], str) and row["reference_answer"].strip()
        assert isinstance(row["expected_spans"], list) and row["expected_spans"]
        assert isinstance(row["required_keywords"], list) and row["required_keywords"]

        span_texts: list[str] = []
        span_files: set[str] = set()
        for span in row["expected_spans"]:
            assert set(span.keys()) == {"file_path", "start_line", "end_line"}
            rel_path = span["file_path"]
            assert isinstance(rel_path, str) and rel_path in EXPECTED_CORPUS_FILES
            target = CORPUS_DIR / rel_path
            assert target.is_file(), f"Missing {target}"
            lines = target.read_text(encoding="utf-8").splitlines()
            start_line = span["start_line"]
            end_line = span["end_line"]
            assert isinstance(start_line, int) and isinstance(end_line, int)
            assert not isinstance(start_line, bool) and not isinstance(end_line, bool)
            assert 1 <= start_line <= end_line <= len(lines), (
                f"{row['id']}: invalid line range {rel_path}:{start_line}-{end_line} (file has {len(lines)} lines)"
            )
            excerpt = "\n".join(lines[start_line - 1 : end_line])
            assert excerpt.strip(), f"{row['id']}: blank excerpt at {rel_path}:{start_line}-{end_line}"
            span_texts.append(excerpt)
            span_files.add(rel_path)

        if row["category"] == "cross_file_flow":
            assert len(span_files) >= 2, f"{row['id']}: cross_file_flow must span >=2 files"

        combined_spans_lower = "\n".join(span_texts).lower()
        ref_answer_lower = row["reference_answer"].lower()
        for keyword in row["required_keywords"]:
            assert isinstance(keyword, str) and keyword.strip()
            kw_lower = keyword.lower()
            assert kw_lower in ref_answer_lower, (
                f"{row['id']}: keyword {keyword!r} missing from reference_answer"
            )
            assert kw_lower in combined_spans_lower, (
                f"{row['id']}: keyword {keyword!r} missing from expected_spans text"
            )
