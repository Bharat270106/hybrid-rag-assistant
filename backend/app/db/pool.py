import re
from pathlib import Path

from psycopg_pool import AsyncConnectionPool

_SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_VECTOR_DIM_RE = re.compile(r"^vector\((\d+)\)$")


def render_schema_sql(embedding_dim: int) -> str:
    """Render schema.sql with the configured pgvector embedding dimension."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim!r}")
    template = _SCHEMA_PATH.read_text(encoding="utf-8")
    return template.replace("__EMBEDDING_DIM__", str(embedding_dim))


def assert_schema_dimension_matches(db_dim: int, active_dim: int) -> None:
    """Raise a clear error when the database vector dimension differs from EMBEDDING_DIM."""
    if db_dim != active_dim:
        raise RuntimeError(
            f"Schema vector dimension mismatch: database chunks.embedding has vector({db_dim}), "
            f"but active EMBEDDING_DIM is {active_dim}. Reset the database or set "
            f"EMBEDDING_DIM={db_dim} and re-ingest."
        )


class Database:
    """Async PostgreSQL connection pool and schema lifecycle manager."""

    def __init__(self, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: AsyncConnectionPool | None = None

    @property
    def pool(self) -> AsyncConnectionPool:
        """Return the active connection pool, raising if not opened."""
        if self._pool is None:
            raise RuntimeError("Database connection pool is not open")
        return self._pool

    async def open(self) -> None:
        """Open the async connection pool."""
        if self._pool is not None:
            return
        pool = AsyncConnectionPool(
            conninfo=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            max_idle=60.0 if self._min_size == 0 else 300.0,
            check=AsyncConnectionPool.check_connection,
            kwargs={"prepare_threshold": None},
            open=False,
        )
        await pool.open()
        self._pool = pool

    async def close(self) -> None:
        """Close the async connection pool if open."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def init_schema(self, embedding_dim: int) -> None:
        """Apply idempotent DDL statements using the configured embedding dimension."""
        sql = render_schema_sql(embedding_dim)
        async with self.pool.connection() as conn, conn.transaction():
            await conn.execute(sql)

    async def verify_embedding_dimension(self, expected_dim: int) -> int:
        """Inspect chunks.embedding vector dimension in PostgreSQL and assert it matches expected_dim."""
        query = """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE n.nspname = current_schema()
              AND c.relname = 'chunks'
              AND a.attname = 'embedding'
              AND NOT a.attisdropped;
        """
        async with self.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(query)
            row = await cur.fetchone()

        if row is None or not row[0]:
            raise RuntimeError("Could not inspect chunks.embedding column in PostgreSQL")

        match = _VECTOR_DIM_RE.match(str(row[0]).strip())
        if match is None:
            raise RuntimeError(f"Unexpected chunks.embedding column type: {row[0]!r}")

        db_dim = int(match.group(1))
        assert_schema_dimension_matches(db_dim=db_dim, active_dim=expected_dim)
        return db_dim
