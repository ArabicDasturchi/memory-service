"""
Structured search endpoint logic.

Unlike /recall which returns formatted prose for LLM context,
/search returns structured results for programmatic use by agent tool calls.
Uses the same hybrid retrieval pipeline but returns raw results.
"""

import logging
from typing import List, Dict, Any, Optional

from src.embedding import generate_embedding
from src.recall import (
    _semantic_search_memories,
    _semantic_search_turns,
    _fulltext_search_turns,
    reciprocal_rank_fusion,
    ScoredItem,
)

logger = logging.getLogger(__name__)


async def search(
    query: str,
    session_id: Optional[str],
    user_id: Optional[str],
    limit: int,
    pool,
) -> List[Dict[str, Any]]:
    """
    Perform structured search across memories and turns.

    Returns structured results (not formatted prose like /recall).

    Args:
        query: Search query string.
        session_id: Optional session filter.
        user_id: Optional user filter.
        limit: Maximum results to return.
        pool: asyncpg connection pool.

    Returns:
        List of result dicts with content, score, session_id, timestamp, metadata.
    """
    if not query.strip():
        return []

    # Generate query embedding
    query_embedding = await generate_embedding(query)

    all_results: List[ScoredItem] = []

    # Search memories if user_id is provided
    if user_id:
        memory_results = await _semantic_search_memories(
            query_embedding, user_id, pool, limit=limit, active_only=False
        )
        all_results.extend(memory_results)

    # Search turns
    if user_id:
        turn_semantic = await _semantic_search_turns(
            query_embedding, user_id, pool, limit=limit
        )
        turn_fts = await _fulltext_search_turns(query, user_id, pool, limit=limit)

        # Fuse turn results
        fused_turns = reciprocal_rank_fusion(turn_semantic, turn_fts)
        all_results.extend(fused_turns)
    elif session_id:
        # Search within a specific session only
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, session_id, content_text, timestamp, metadata,
                       1 - (embedding <=> $1::vector) AS similarity
                FROM turns
                WHERE session_id = $2
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> $1::vector
                LIMIT $3
                """,
                query_embedding,
                session_id,
                limit,
            )

        for row in rows:
            all_results.append(ScoredItem(
                id=str(row["id"]),
                content=row["content_text"][:500],
                score=float(row["similarity"]) if row["similarity"] else 0.0,
                source="turn",
                turn_id=str(row["id"]),
                session_id=row["session_id"],
                timestamp=row["timestamp"].isoformat() if row["timestamp"] else None,
            ))

    # Sort all results by score and deduplicate
    seen_ids = set()
    unique_results = []
    for item in sorted(all_results, key=lambda x: x.score, reverse=True):
        if item.id not in seen_ids:
            seen_ids.add(item.id)
            unique_results.append(item)

    # Format results for the response
    formatted = []
    for item in unique_results[:limit]:
        formatted.append({
            "content": item.content,
            "score": round(item.score, 4),
            "session_id": item.session_id or "",
            "timestamp": item.timestamp or "",
            "metadata": item.metadata,
        })

    logger.info("Search returned %d results for query: %s", len(formatted), query[:50])
    return formatted
