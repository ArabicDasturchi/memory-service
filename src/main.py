"""
FastAPI application — the main entry point for the Memory Service.

Implements all 7 required HTTP endpoints per the Higgsfield contract:
  GET  /health
  POST /turns
  POST /recall
  POST /search
  GET  /users/{user_id}/memories
  DELETE /sessions/{session_id}
  DELETE /users/{user_id}

Plus error handling, auth middleware, and lifecycle management.
"""

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Response, Depends
from fastapi.responses import JSONResponse

from src.config import settings
from src.database import init_db, close_db, get_pool
from src.embedding import generate_embedding
from src.extraction import process_turn_extraction
from src.recall import recall as recall_pipeline
from src.search import search as search_pipeline
from src.schemas import (
    TurnRequest,
    TurnResponse,
    RecallRequest,
    RecallResponse,
    Citation,
    SearchRequest,
    SearchResponse,
    SearchResult,
    MemoriesResponse,
    MemoryOut,
)

# ── Logging ─────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifecycle ───────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    logger.info("Starting Memory Service...")
    await init_db()
    logger.info("Memory Service ready")
    yield
    logger.info("Shutting down Memory Service...")
    await close_db()


# ── App ─────────────────────────────────────────────────────────

app = FastAPI(
    title="Memory Service",
    description="AI Agent Memory Service — Higgsfield Engineering Challenge",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Auth Middleware ─────────────────────────────────────────────

@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    """Optional Bearer token auth if MEMORY_AUTH_TOKEN is set."""
    if settings.memory_auth_token:
        # Skip auth for health endpoint
        if request.url.path == "/health":
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            if token != settings.memory_auth_token:
                return JSONResponse(status_code=401, content={"error": "Invalid token"})
        else:
            return JSONResponse(status_code=401, content={"error": "Missing Authorization header"})

    return await call_next(request)


# ── Error Handlers ──────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all error handler to prevent crashes."""
    logger.error("Unhandled exception on %s %s: %s", request.method, request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail},
    )


# ── Endpoints ───────────────────────────────────────────────────


@app.get("/health")
async def health():
    """Liveness/readiness probe. Returns 200 when ready to serve traffic."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute("SELECT 1")
        return {"status": "healthy", "service": "memory-service"}
    except Exception as e:
        logger.error("Health check failed: %s", e)
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": str(e)},
        )


@app.post("/turns", status_code=201)
async def create_turn(turn: TurnRequest):
    """
    Ingest a completed conversation turn.

    Persists the turn, runs extraction, and returns when done.
    After this returns, the turn and any extracted memories are
    immediately queryable via /recall.
    """
    pool = get_pool()
    turn_id = str(uuid.uuid4())

    # Build content_text from messages
    content_parts = []
    messages_data = []
    for msg in turn.messages:
        role = msg.role.value.capitalize()
        if msg.name:
            content_parts.append(f"{role} ({msg.name}): {msg.content}")
        else:
            content_parts.append(f"{role}: {msg.content}")
        messages_data.append(msg.model_dump())

    content_text = "\n".join(content_parts)

    # Parse timestamp
    try:
        ts = datetime.fromisoformat(turn.timestamp.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        ts = datetime.now(timezone.utc)

    # Generate turn embedding
    embedding = await generate_embedding(content_text)

    # Store the turn
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO turns (id, session_id, user_id, messages, timestamp,
                             metadata, content_text, embedding, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            uuid.UUID(turn_id),
            turn.session_id,
            turn.user_id,
            json.dumps(messages_data),
            ts,
            json.dumps(turn.metadata) if turn.metadata else "{}",
            content_text,
            embedding,
            datetime.now(timezone.utc),
        )

    logger.info(
        "Stored turn %s (session=%s, user=%s, messages=%d)",
        turn_id, turn.session_id, turn.user_id, len(turn.messages),
    )

    # Run extraction pipeline (synchronous — must complete before returning)
    try:
        memory_ids = await process_turn_extraction(
            turn_id=turn_id,
            messages=messages_data,
            session_id=turn.session_id,
            user_id=turn.user_id,
            pool=pool,
        )
        logger.info("Extraction complete: %d memories from turn %s", len(memory_ids), turn_id)
    except Exception as e:
        # Extraction failure should not prevent turn storage
        logger.error("Extraction failed for turn %s: %s", turn_id, e)

    return TurnResponse(id=turn_id)


@app.post("/recall")
async def recall_endpoint(req: RecallRequest):
    """
    Return relevant context for the upcoming agent turn.

    Primary signal endpoint — most of the eval scores this.
    Returns formatted text + citations.
    """
    pool = get_pool()

    context, citations_raw = await recall_pipeline(
        query=req.query,
        session_id=req.session_id,
        user_id=req.user_id,
        max_tokens=req.max_tokens,
        pool=pool,
    )

    citations = [
        Citation(
            turn_id=c["turn_id"],
            score=c["score"],
            snippet=c["snippet"],
        )
        for c in citations_raw
        if c.get("turn_id")
    ]

    return RecallResponse(context=context, citations=citations)


@app.post("/search")
async def search_endpoint(req: SearchRequest):
    """
    Explicit search invoked by an agent tool call.

    Returns structured results (not formatted prose).
    """
    pool = get_pool()

    results = await search_pipeline(
        query=req.query,
        session_id=req.session_id,
        user_id=req.user_id,
        limit=req.limit,
        pool=pool,
    )

    return SearchResponse(
        results=[
            SearchResult(
                content=r["content"],
                score=r["score"],
                session_id=r["session_id"],
                timestamp=r["timestamp"],
                metadata=r.get("metadata", {}),
            )
            for r in results
        ]
    )


@app.get("/users/{user_id}/memories")
async def get_user_memories(user_id: str):
    """
    Return all stored memories for a user.

    Returns both active and superseded memories for inspection.
    Active memories represent current knowledge; superseded memories
    show the evolution history.
    """
    pool = get_pool()

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, type, key, value, confidence, source_session,
                   source_turn, created_at, updated_at, supersedes, active
            FROM memories
            WHERE user_id = $1
            ORDER BY
                active DESC,
                updated_at DESC
            """,
            user_id,
        )

    memories = []
    for row in rows:
        memories.append(MemoryOut(
            id=str(row["id"]),
            type=row["type"],
            key=row["key"],
            value=row["value"],
            confidence=row["confidence"] or 1.0,
            source_session=row["source_session"],
            source_turn=str(row["source_turn"]) if row["source_turn"] else "",
            created_at=row["created_at"].isoformat() if row["created_at"] else "",
            updated_at=row["updated_at"].isoformat() if row["updated_at"] else "",
            supersedes=str(row["supersedes"]) if row["supersedes"] else None,
            active=row["active"],
        ))

    return MemoriesResponse(memories=memories)


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session(session_id: str):
    """
    Delete all data associated with a session.

    Removes turns and memories sourced from this session.
    Handles supersession chain cleanup gracefully.
    """
    pool = get_pool()

    async with pool.acquire() as conn:
        # Clear supersedes references pointing to memories we're about to delete
        await conn.execute(
            """
            UPDATE memories
            SET supersedes = NULL
            WHERE supersedes IN (
                SELECT id FROM memories WHERE source_session = $1
            )
            """,
            session_id,
        )

        # Delete memories from this session
        deleted_memories = await conn.execute(
            "DELETE FROM memories WHERE source_session = $1",
            session_id,
        )

        # Delete turns from this session
        deleted_turns = await conn.execute(
            "DELETE FROM turns WHERE session_id = $1",
            session_id,
        )

    logger.info(
        "Deleted session %s: %s turns, %s memories",
        session_id, deleted_turns, deleted_memories,
    )

    return Response(status_code=204)


@app.delete("/users/{user_id}", status_code=204)
async def delete_user(user_id: str):
    """
    Delete all data associated with a user.

    Removes all turns, memories, and sessions for the user.
    """
    pool = get_pool()

    async with pool.acquire() as conn:
        # Clear supersedes references first
        await conn.execute(
            """
            UPDATE memories
            SET supersedes = NULL
            WHERE user_id = $1
            """,
            user_id,
        )

        # Delete memories
        deleted_memories = await conn.execute(
            "DELETE FROM memories WHERE user_id = $1",
            user_id,
        )

        # Delete turns
        deleted_turns = await conn.execute(
            "DELETE FROM turns WHERE user_id = $1",
            user_id,
        )

    logger.info(
        "Deleted user %s: %s turns, %s memories",
        user_id, deleted_turns, deleted_memories,
    )

    return Response(status_code=204)
