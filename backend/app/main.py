from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.core.config import Settings, get_settings
from app.db.pool import Database


def create_app(
    settings: Settings | None = None,
    db: Database | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    resolved_db = db or Database(resolved_settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = resolved_settings
        app.state.db = resolved_db
        await resolved_db.open()
        try:
            await resolved_db.init_schema(resolved_settings.embedding_dim)
            await resolved_db.verify_embedding_dimension(resolved_settings.embedding_dim)
            yield
        finally:
            await resolved_db.close()

    app = FastAPI(
        title="Hybrid RAG Codebase & Docs Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        active_settings: Settings = app.state.settings
        active_db: Database = app.state.db
        base_payload = {
            "embedding_provider": active_settings.embedding_provider,
            "embedding_model": active_settings.embedding_model,
            "embedding_dim": active_settings.embedding_dim,
            "llm_provider": active_settings.llm_provider,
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
