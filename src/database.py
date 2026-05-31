"""
Database connection management using asyncpg with pgvector support.
Provides connection pooling and table initialization.
"""

import asyncpg
import logging
import os
from pathlib import Path
from pgvector.asyncpg import register_vector

from src.config import settings

logger = logging.getLogger(__name__)

# Global connection pool
_pool: asyncpg.Pool | None = None


async def _init_connection(conn: asyncpg.Connection):
    """Initialize each connection with pgvector type codec."""
    await register_vector(conn)


async def init_db() -> asyncpg.Pool:
    """
    Initialize the database connection pool and run schema migrations.
    Called once at application startup.
    """
    global _pool

    logger.info("Connecting to database: %s", settings.database_url.split("@")[-1])

    _pool = await asyncpg.create_pool(
        dsn=settings.database_url,
        min_size=2,
        max_size=10,
        init=_init_connection,
    )

    # Run schema initialization
    init_sql_path = Path(__file__).parent.parent / "scripts" / "init_db.sql"
    if init_sql_path.exists():
        init_sql = init_sql_path.read_text()
        async with _pool.acquire() as conn:
            await conn.execute(init_sql)
        logger.info("Database schema initialized successfully")
    else:
        logger.warning("init_db.sql not found at %s", init_sql_path)

    # Create HNSW indexes after data exists (safe to re-run)
    async with _pool.acquire() as conn:
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_turns_embedding 
            ON turns USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_memories_embedding 
            ON memories USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """)
    logger.info("Vector indexes ensured")

    return _pool


async def close_db():
    """Close the database connection pool."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
        logger.info("Database connection pool closed")


def get_pool() -> asyncpg.Pool:
    """Get the current connection pool. Raises if not initialized."""
    if _pool is None:
        raise RuntimeError("Database pool not initialized. Call init_db() first.")
    return _pool
