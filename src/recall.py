"""
Hybrid recall pipeline with context assembly.

Implements a multi-stage retrieval strategy:
1. Query understanding and expansion
2. Parallel retrieval: semantic search + full-text search on both memories and turns
3. Reciprocal Rank Fusion (RRF) to merge results
4. Priority-based context assembly under token budget:
   - Priority 1: Active user facts (always included first)
   - Priority 2: Query-relevant memories (ranked by RRF score)
   - Priority 3: Recent context from current session
   - Priority 4: Cross-session relevant turns

This approach beats vanilla cosine-top-k by combining semantic and keyword
matching, with explicit priority logic for context assembly.
"""

import logging
import uuid
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

from src.config import settings
from src.embedding import generate_embedding
from src.tokenizer import count_tokens, truncate_to_tokens

logger = logging.getLogger(__name__)

# RRF constant — standard value from the original RRF paper
RRF_K = 60


@dataclass
class ScoredItem:
    """A scored item from retrieval, used for RRF fusion."""
    id: str
    content: str
    score: float
    source: str  # "memory" or "turn"
    turn_id: Optional[str] = None
    session_id: Optional[str] = None
    timestamp: Optional[str] = None
    memory_type: Optional[str] = None
    memory_key: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ContextAssembler:
    """
    Assembles recall context under a token budget with explicit priority logic.

    Priority order (highest first):
    1. Known facts about the user (stable, high-value)
    2. Query-relevant memories
    3. Relevant conversation snippets
    4. Recent session context
    """

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.sections: List[str] = []
        self.used_tokens = 0
        self.citations: List[Dict[str, Any]] = []

    def _tokens_remaining(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    def add_section(self, title: str, items: List[str], turn_ids: Optional[List[Tuple[str, float]]] = None) -> int:
        """
        Add a section to the context if budget allows.

        Args:
            title: Section header (e.g., "Known facts about this user")
            items: List of bullet points
            turn_ids: Optional list of (turn_id, score) for citations

        Returns:
            Number of items actually added.
        """
        if not items or self._tokens_remaining() <= 0:
            return 0

        header = f"## {title}\n"
        header_tokens = count_tokens(header)

        if header_tokens >= self._tokens_remaining():
            return 0

        remaining_after_header = self._tokens_remaining() - header_tokens
        added_items = []
        total_item_tokens = 0

        for i, item in enumerate(items):
            bullet = f"- {item}\n"
            bullet_tokens = count_tokens(bullet)

            if total_item_tokens + bullet_tokens > remaining_after_header:
                break

            added_items.append(bullet)
            total_item_tokens += bullet_tokens

            # Track citation if we have turn_id info
            if turn_ids and i < len(turn_ids):
                tid, score = turn_ids[i]
                if tid:
                    self.citations.append({
                        "turn_id": tid,
                        "score": round(score, 4),
                        "snippet": item[:200],
                    })

        if not added_items:
            return 0

        section = header + "".join(added_items) + "\n"
        self.sections.append(section)
        self.used_tokens += header_tokens + total_item_tokens

        return len(added_items)

    def build(self) -> str:
        """Build the final context string."""
        return "".join(self.sections).strip()


# ── Retrieval Functions ─────────────────────────────────────────


async def _semantic_search_memories(
    query_embedding: List[float],
    user_id: str,
    pool,
    limit: int = 20,
    active_only: bool = True,
) -> List[ScoredItem]:
    """Search memories by embedding similarity."""
    active_clause = "AND active = TRUE" if active_only else ""

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT id, type, key, value, confidence, source_session, source_turn,
                   created_at, updated_at, active,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM memories
            WHERE user_id = $2
              AND embedding IS NOT NULL
              {active_clause}
            ORDER BY embedding <=> $1::vector
            LIMIT $3
            """,
            query_embedding,
            user_id,
            limit,
        )

    results = []
    for row in rows:
        results.append(ScoredItem(
            id=str(row["id"]),
            content=f"{row['key']}: {row['value']}",
            score=float(row["similarity"]) if row["similarity"] else 0.0,
            source="memory",
            turn_id=str(row["source_turn"]) if row["source_turn"] else None,
            session_id=row["source_session"],
            timestamp=row["updated_at"].isoformat() if row["updated_at"] else None,
            memory_type=row["type"],
            memory_key=row["key"],
        ))

    return results


async def _semantic_search_turns(
    query_embedding: List[float],
    user_id: str,
    pool,
    limit: int = 10,
    exclude_session: Optional[str] = None,
) -> List[ScoredItem]:
    """Search turns by embedding similarity."""
    exclude_clause = ""
    params = [query_embedding, user_id, limit]

    if exclude_session:
        exclude_clause = "AND session_id != $4"
        params.append(exclude_session)

    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT id, session_id, content_text, timestamp, metadata,
                   1 - (embedding <=> $1::vector) AS similarity
            FROM turns
            WHERE user_id = $2
              AND embedding IS NOT NULL
              {exclude_clause}
            ORDER BY embedding <=> $1::vector
            LIMIT $3
            """,
            *params,
        )

    results = []
    for row in rows:
        results.append(ScoredItem(
            id=str(row["id"]),
            content=row["content_text"][:500],  # Truncate for context
            score=float(row["similarity"]) if row["similarity"] else 0.0,
            source="turn",
            turn_id=str(row["id"]),
            session_id=row["session_id"],
            timestamp=row["timestamp"].isoformat() if row["timestamp"] else None,
        ))

    return results


async def _fulltext_search_turns(
    query: str,
    user_id: str,
    pool,
    limit: int = 10,
) -> List[ScoredItem]:
    """Search turns using PostgreSQL full-text search (BM25-like ranking)."""
    # Create a tsquery from the query string
    # Use plainto_tsquery for robustness with arbitrary user input
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, session_id, content_text, timestamp, metadata,
                   ts_rank_cd(to_tsvector('english', content_text),
                              plainto_tsquery('english', $1)) AS rank
            FROM turns
            WHERE user_id = $2
              AND to_tsvector('english', content_text) @@ plainto_tsquery('english', $1)
            ORDER BY rank DESC
            LIMIT $3
            """,
            query,
            user_id,
            limit,
        )

    results = []
    for row in rows:
        results.append(ScoredItem(
            id=str(row["id"]),
            content=row["content_text"][:500],
            score=float(row["rank"]) if row["rank"] else 0.0,
            source="turn",
            turn_id=str(row["id"]),
            session_id=row["session_id"],
            timestamp=row["timestamp"].isoformat() if row["timestamp"] else None,
        ))

    return results


async def _get_user_facts(
    user_id: str,
    pool,
) -> List[Dict[str, Any]]:
    """Get all active facts and preferences for a user (highest priority context)."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT m.id, m.type, m.key, m.value, m.confidence, m.source_session,
                   m.source_turn, m.created_at, m.updated_at, m.supersedes,
                   (SELECT m2.value FROM memories m2 WHERE m2.id = m.supersedes) AS previous_value
            FROM memories m
            WHERE m.user_id = $1 AND m.active = TRUE
            ORDER BY
                CASE m.type
                    WHEN 'fact' THEN 1
                    WHEN 'preference' THEN 2
                    WHEN 'opinion' THEN 3
                    WHEN 'event' THEN 4
                    ELSE 5
                END,
                m.confidence DESC,
                m.updated_at DESC
            """,
            user_id,
        )

    return [dict(row) for row in rows]


async def _get_recent_session_turns(
    session_id: str,
    pool,
    limit: int = 5,
) -> List[ScoredItem]:
    """Get the most recent turns from a specific session."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, session_id, content_text, timestamp, metadata
            FROM turns
            WHERE session_id = $1
            ORDER BY timestamp DESC
            LIMIT $2
            """,
            session_id,
            limit,
        )

    results = []
    for row in rows:
        results.append(ScoredItem(
            id=str(row["id"]),
            content=row["content_text"][:500],
            score=1.0,  # Recent turns get high base score
            source="turn",
            turn_id=str(row["id"]),
            session_id=row["session_id"],
            timestamp=row["timestamp"].isoformat() if row["timestamp"] else None,
        ))

    # Reverse to chronological order
    results.reverse()
    return results


# ── Reciprocal Rank Fusion ──────────────────────────────────────


def reciprocal_rank_fusion(
    *ranked_lists: List[ScoredItem],
    k: int = RRF_K,
) -> List[ScoredItem]:
    """
    Merge multiple ranked result lists using Reciprocal Rank Fusion.

    RRF score = Σ 1/(k + rank_i) for each list containing the item.
    Items appearing in multiple lists get boosted.
    """
    scores: Dict[str, float] = {}
    items: Dict[str, ScoredItem] = {}

    for ranked_list in ranked_lists:
        for rank, item in enumerate(ranked_list):
            rrf_score = 1.0 / (k + rank + 1)
            item_key = item.id
            scores[item_key] = scores.get(item_key, 0.0) + rrf_score
            if item_key not in items:
                items[item_key] = item

    # Sort by RRF score descending
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

    results = []
    for item_id in sorted_ids:
        item = items[item_id]
        item.score = scores[item_id]
        results.append(item)

    return results


# ── Main Recall Function ───────────────────────────────────────


async def recall(
    query: str,
    session_id: str,
    user_id: Optional[str],
    max_tokens: int,
    pool,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Main recall function implementing the full hybrid retrieval pipeline.

    Args:
        query: The recall query.
        session_id: Current session.
        user_id: Target user.
        max_tokens: Token budget for the context.
        pool: asyncpg connection pool.

    Returns:
        Tuple of (context_string, citations_list).
    """
    if not user_id:
        return "", []

    assembler = ContextAssembler(max_tokens)

    # Step 1: Generate query embedding
    query_embedding = await generate_embedding(query)

    # Step 2: Retrieve user facts (highest priority)
    user_facts = await _get_user_facts(user_id, pool)

    # Step 3: Parallel retrieval from multiple sources
    # 3a: Semantic search on memories (query-relevant)
    memory_semantic = await _semantic_search_memories(query_embedding, user_id, pool, limit=20)

    # 3b: Semantic search on turns
    turn_semantic = await _semantic_search_turns(query_embedding, user_id, pool, limit=10)

    # 3c: Full-text search on turns (BM25-like)
    turn_fts = await _fulltext_search_turns(query, user_id, pool, limit=10)

    # 3d: Recent turns from current session
    recent_turns = await _get_recent_session_turns(session_id, pool, limit=5)

    # Step 4: RRF fusion of turn results
    fused_turns = reciprocal_rank_fusion(turn_semantic, turn_fts)

    # Step 5: Assemble context under token budget

    # Priority 1: Known user facts
    if user_facts:
        fact_items = []
        fact_turn_ids = []
        for fact in user_facts:
            item_text = fact["value"]
            # Add provenance for superseded facts
            if fact.get("previous_value"):
                updated_date = fact["updated_at"].strftime("%Y-%m-%d") if fact["updated_at"] else "unknown"
                item_text += f" (updated {updated_date}; previously: {fact['previous_value']})"
            elif fact["updated_at"]:
                updated_date = fact["updated_at"].strftime("%Y-%m-%d")
                item_text += f" (as of {updated_date})"

            fact_items.append(item_text)
            fact_turn_ids.append(
                (str(fact["source_turn"]) if fact["source_turn"] else None, fact.get("confidence", 1.0))
            )

        assembler.add_section("Known facts about this user", fact_items, fact_turn_ids)

    # Priority 2: Query-relevant memories (that aren't already in facts)
    fact_ids = {str(f["id"]) for f in user_facts}
    relevant_memories = [m for m in memory_semantic if m.id not in fact_ids and m.score > 0.3]

    if relevant_memories:
        mem_items = []
        mem_turn_ids = []
        for mem in relevant_memories[:15]:
            # Format with timestamp if available
            if mem.timestamp:
                date_str = mem.timestamp[:10]
                mem_items.append(f"[{date_str}] {mem.content}")
            else:
                mem_items.append(mem.content)
            mem_turn_ids.append((mem.turn_id, mem.score))

        assembler.add_section("Relevant memories", mem_items, mem_turn_ids)

    # Priority 3: Relevant conversation snippets from other sessions
    if fused_turns:
        turn_items = []
        turn_ids = []
        for turn in fused_turns[:10]:
            if turn.timestamp:
                date_str = turn.timestamp[:10]
                # Truncate long content
                content = turn.content[:300]
                turn_items.append(f"[{date_str}] {content}")
            else:
                turn_items.append(turn.content[:300])
            turn_ids.append((turn.turn_id, turn.score))

        assembler.add_section("Relevant from past conversations", turn_items, turn_ids)

    # Priority 4: Recent context from current session (lowest priority)
    if recent_turns:
        recent_items = []
        recent_ids = []
        for turn in recent_turns:
            content = turn.content[:300]
            if turn.timestamp:
                date_str = turn.timestamp[:10]
                recent_items.append(f"[{date_str}] {content}")
            else:
                recent_items.append(content)
            recent_ids.append((turn.turn_id, turn.score))

        assembler.add_section("Recent conversation context", recent_items, recent_ids)

    context = assembler.build()
    citations = assembler.citations

    logger.info(
        "Recall assembled: %d tokens, %d citations (query=%s, user=%s)",
        count_tokens(context), len(citations), query[:50], user_id,
    )

    return context, citations
