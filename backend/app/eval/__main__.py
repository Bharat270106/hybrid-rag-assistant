import argparse
import asyncio
from pathlib import Path
from uuid import UUID

from app.core.config import get_settings
from app.db.pool import Database, assert_schema_dimension_matches
from app.eval.runner import EvalRunner, normalize_strategies
from app.ingestion.service import IngestionService, normalize_chunk_sizes
from app.providers.embeddings import create_embedding_provider
from app.providers.llm import create_llm_provider
from app.retrieval.retriever import HybridRetriever, RetrievalStrategy


def parse_csv_ints(raw: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    values: list[int] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        values.append(int(cleaned))
    return normalize_chunk_sizes(values)


def parse_csv_strategies(raw: str) -> list[RetrievalStrategy]:
    """Parse a comma-separated list of retrieval strategy names."""
    values = [token.strip() for token in raw.split(",") if token.strip()]
    return normalize_strategies(values)  # type: ignore[arg-type]


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for python -m app.eval."""
    parser = argparse.ArgumentParser(
        prog="python -m app.eval",
        description="Run the Hybrid RAG retrieval and grounding benchmark suite.",
    )
    parser.add_argument(
        "--chunk-sizes",
        default="256,512,1024",
        help="Comma-separated chunk sizes to sweep (default: 256,512,1024).",
    )
    parser.add_argument(
        "--strategies",
        default="bm25,vector,hybrid_rrf",
        help="Comma-separated strategies to sweep (default: bm25,vector,hybrid_rrf).",
    )
    parser.add_argument(
        "--judge",
        choices=("deterministic", "llm"),
        default="deterministic",
        help="Grounding judge mode (default: deterministic).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="Reciprocal Rank Fusion constant k (default: 60).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of chunks to retrieve per query (default: 10, minimum: 10).",
    )
    parser.add_argument(
        "--repo-id",
        type=UUID,
        default=None,
        help="Optional existing repository UUID to benchmark instead of eval/corpus.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to a custom JSONL evaluation dataset.",
    )
    parser.add_argument(
        "--update-readme",
        action="store_true",
        help="Update README.md between BENCHMARK_START and BENCHMARK_END markers.",
    )
    return parser


async def _run_cli(args: argparse.Namespace) -> dict:
    chunk_sizes = parse_csv_ints(args.chunk_sizes)
    strategies = parse_csv_strategies(args.strategies)
    if args.top_k < 10:
        raise ValueError(f"top_k must be >= 10, got {args.top_k!r}")

    settings = get_settings()
    embedding_provider = create_embedding_provider(settings)
    llm_provider = create_llm_provider(settings)
    assert_schema_dimension_matches(
        db_dim=settings.embedding_dim,
        active_dim=embedding_provider.dimension,
    )

    db = Database(settings.database_url)
    await db.open()
    try:
        await db.init_schema(settings.embedding_dim)
        await db.verify_embedding_dimension(embedding_provider.dimension)

        ingestion_service = IngestionService(
            db=db,
            embedding_provider=embedding_provider,
            settings=settings,
        )
        retriever = HybridRetriever(
            db=db,
            embedding_provider=embedding_provider,
        )
        runner = EvalRunner(
            db=db,
            settings=settings,
            ingestion_service=ingestion_service,
            retriever=retriever,
            llm_provider=llm_provider,
            dataset_path=args.dataset,
        )
        return await runner.run_sweep(
            chunk_sizes=chunk_sizes,
            strategies=strategies,
            judge_mode=args.judge,
            rrf_k=args.rrf_k,
            top_k=args.top_k,
            repo_id=args.repo_id,
            update_readme=args.update_readme,
            persist=True,
        )
    finally:
        await db.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the evaluation harness."""
    parser = build_parser()
    args = parser.parse_args(argv)
    result = asyncio.run(_run_cli(args))
    print(result["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
