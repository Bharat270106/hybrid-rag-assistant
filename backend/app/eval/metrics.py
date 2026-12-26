from pathlib import Path
from typing import Any

BENCHMARK_START = "<!-- BENCHMARK_START -->"
BENCHMARK_END = "<!-- BENCHMARK_END -->"


def _normalize_repo_path(path: str) -> str:
    normalized = path.replace("\\", "/").strip()
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def spans_overlap(
    chunk_file: str,
    chunk_start: int,
    chunk_end: int,
    expected: list[dict[str, Any]],
) -> bool:
    """Return True if a chunk's file and line range overlaps any expected ground-truth span."""
    start = _validate_positive_int(chunk_start, "chunk_start")
    end = _validate_positive_int(chunk_end, "chunk_end")
    if end < start:
        raise ValueError(
            f"chunk_end ({end}) must be greater than or equal to chunk_start ({start})"
        )
    if not expected:
        return False

    target_file = _normalize_repo_path(chunk_file)
    for span in expected:
        if not isinstance(span, dict):
            raise TypeError(f"Expected span must be a dict, got {type(span).__name__}")
        raw_path = span.get("file_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Expected span missing valid 'file_path': {span!r}")
        span_start = _validate_positive_int(span.get("start_line"), "start_line")
        span_end = _validate_positive_int(span.get("end_line"), "end_line")
        if span_end < span_start:
            raise ValueError(
                f"Expected span end_line ({span_end}) must be >= start_line ({span_start})"
            )
        if (
            _normalize_repo_path(raw_path) == target_file
            and start <= span_end
            and end >= span_start
        ):
            return True
    return False


def compute_recall_at_k(hits: list[bool], k: int) -> float:
    """Return 1.0 if at least one relevant hit appears within the top-k ranks, else 0.0."""
    limit = _validate_positive_int(k, "k")
    return 1.0 if any(hits[:limit]) else 0.0


def compute_mrr_at_k(hits: list[bool], k: int) -> float:
    """Return reciprocal rank (1/rank) of the first relevant hit within top-k, else 0.0."""
    limit = _validate_positive_int(k, "k")
    for rank, is_hit in enumerate(hits[:limit], start=1):
        if is_hit:
            return 1.0 / rank
    return 0.0


def percentile_ms(values: list[float], pct: float) -> float:
    """Compute a linearly interpolated percentile (0..100) for latency values in milliseconds."""
    if isinstance(pct, bool) or not (0.0 <= float(pct) <= 100.0):
        raise ValueError(f"pct must be between 0 and 100, got {pct!r}")
    if not values:
        return 0.0

    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]

    pos = (float(pct) / 100.0) * (len(ordered) - 1)
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def render_benchmark_markdown(
    summary_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> str:
    """Render evaluation sweep summary rows and run metadata as a Markdown benchmark block."""
    dataset_name = metadata.get("dataset_name", "dataset.jsonl")
    query_count = metadata.get("query_count", 0)
    embedding_model = metadata.get("embedding_model", "unknown")
    embedding_dim = metadata.get("embedding_dim", "unknown")
    llm_provider = metadata.get("llm_provider", "unknown")
    judge_mode = metadata.get("judge_mode", "deterministic")
    rrf_k = metadata.get("rrf_k", 60)
    completed_at = metadata.get("completed_at")

    meta_parts = [
        f"Dataset: `{dataset_name}` ({query_count} queries)",
        f"Embeddings: `{embedding_model}` (`dim={embedding_dim}`)",
        f"LLM: `{llm_provider}`",
        f"Judge: `{judge_mode}`",
        f"RRF k: `{rrf_k}`",
    ]
    if completed_at:
        meta_parts.append(f"Updated: `{completed_at}`")

    lines = [
        " | ".join(meta_parts),
        "",
        "| Chunk Size | Strategy | Recall@5 | Recall@10 | MRR@10 | Latency p50 (ms) | Latency p95 (ms) | Hallucination Rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary_rows:
        chunk_size = row["chunk_size"]
        strategy = row["strategy"]
        recall_5 = float(row["recall_at_5"])
        recall_10 = float(row["recall_at_10"])
        mrr_10 = float(row["mrr_at_10"])
        p50_ms = float(row["latency_p50_ms"])
        p95_ms = float(row["latency_p95_ms"])
        hallucination_pct = float(row["hallucination_rate"]) * 100.0
        lines.append(
            f"| {chunk_size} | `{strategy}` | {recall_5:.3f} | {recall_10:.3f} | "
            f"{mrr_10:.3f} | {p50_ms:.1f} | {p95_ms:.1f} | {hallucination_pct:.1f}% |"
        )
    return "\n".join(lines)


def update_readme_benchmarks(readme_path: Path, markdown_block: str) -> None:
    """Replace content strictly between BENCHMARK_START and BENCHMARK_END markers."""
    content = readme_path.read_text(encoding="utf-8")

    start_count = content.count(BENCHMARK_START)
    end_count = content.count(BENCHMARK_END)
    if start_count == 0:
        raise ValueError(f"Missing {BENCHMARK_START} marker in {readme_path}")
    if end_count == 0:
        raise ValueError(f"Missing {BENCHMARK_END} marker in {readme_path}")
    if start_count > 1 or end_count > 1:
        raise ValueError(
            f"Found multiple benchmark markers in {readme_path}; expected exactly one pair"
        )

    start_idx = content.index(BENCHMARK_START)
    end_idx = content.index(BENCHMARK_END)
    if end_idx < start_idx:
        raise ValueError(
            f"{BENCHMARK_END} appears before {BENCHMARK_START} in {readme_path}"
        )

    before = content[: start_idx + len(BENCHMARK_START)]
    after = content[end_idx:]
    body = markdown_block.strip()
    replacement = f"\n{body}\n" if body else "\n"
    readme_path.write_text(f"{before}{replacement}{after}", encoding="utf-8")
