from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.eval import router as eval_router
from app.api.query import router as query_router
from app.api.repos import router as repos_router
from app.core.config import Settings, get_settings
from app.db.pool import Database, assert_schema_dimension_matches
from app.eval.runner import EvalRunner
from app.ingestion.service import IngestionService
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.embeddings import create_embedding_provider
from app.providers.llm import create_llm_provider
from app.retrieval.retriever import HybridRetriever


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    ingestion_service: IngestionService | None = None,
    retriever: HybridRetriever | None = None,
    eval_runner: EvalRunner | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    resolved_db = db or Database(
        resolved_settings.database_url,
        min_size=0 if resolved_settings.is_vercel else 1,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_embedding_provider = embedding_provider or create_embedding_provider(
            resolved_settings
        )
        resolved_llm_provider = llm_provider or create_llm_provider(resolved_settings)
        assert_schema_dimension_matches(
            db_dim=resolved_settings.embedding_dim,
            active_dim=resolved_embedding_provider.dimension,
        )
        resolved_ingestion_service = ingestion_service or IngestionService(
            db=resolved_db,
            embedding_provider=resolved_embedding_provider,
            settings=resolved_settings,
        )
        resolved_retriever = retriever or HybridRetriever(
            db=resolved_db,
            embedding_provider=resolved_embedding_provider,
        )
        resolved_eval_runner = eval_runner or EvalRunner(
            db=resolved_db,
            settings=resolved_settings,
            ingestion_service=resolved_ingestion_service,
            retriever=resolved_retriever,
            llm_provider=resolved_llm_provider,
        )

        app.state.settings = resolved_settings
        app.state.db = resolved_db
        app.state.embedding_provider = resolved_embedding_provider
        app.state.llm_provider = resolved_llm_provider
        app.state.ingestion_service = resolved_ingestion_service
        app.state.retriever = resolved_retriever
        app.state.eval_runner = resolved_eval_runner

        await resolved_db.open()
        try:
            await resolved_db.init_schema(resolved_settings.embedding_dim)
            await resolved_db.verify_embedding_dimension(
                resolved_embedding_provider.dimension
            )
            yield
        finally:
            await resolved_db.close()

    app = FastAPI(
        title="Hybrid RAG Codebase & Docs Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )
    cors_origins = resolved_settings.get_cors_origins()
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "Authorization"],
            allow_credentials=False,
        )
    app.include_router(repos_router)
    app.include_router(query_router)
    app.include_router(eval_router)

    @app.get("/health")
    async def health():
        active_settings: Settings = app.state.settings
        active_db: Database = app.state.db
        active_llm_provider: LLMProvider = app.state.llm_provider
        base_payload = {
            "embedding_provider": active_settings.embedding_provider,
            "embedding_model": active_settings.embedding_model,
            "embedding_dim": active_settings.embedding_dim,
            "llm_provider": active_llm_provider.name,
            "admin_required": bool(active_settings.admin_api_key),
            "local_ingestion_enabled": not active_settings.disable_local_ingestion,
            "max_upload_bytes": active_settings.max_upload_bytes,
        }
        try:
            async with active_db.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
                )
                row = await cur.fetchone()
        except (psycopg.Error, RuntimeError, OSError) as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "database": "error",
                    "pgvector": None,
                    "detail": str(exc),
                    **base_payload,
                },
            )

        if row is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "degraded",
                    "database": "ok",
                    "pgvector": None,
                    "detail": "pgvector extension is not installed",
                    **base_payload,
                },
            )

        return {
            "status": "ok",
            "database": "ok",
            "pgvector": row[0],
            **base_payload,
        }

    return app
