"""
Memory extraction pipeline.

Converts raw conversation turns into structured, queryable memories using
GPT-4o-mini for extraction and conflict resolution. Handles:
- Personal facts (employment, location, family, pets)
- Preferences and opinions
- Corrections ("actually, I meant...")
- Implicit facts ("walking Biscuit" → has a pet named Biscuit)
- Fact evolution and contradiction detection
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

from openai import AsyncOpenAI

from src.config import settings
from src.schemas import ExtractedMemory, ConflictResolution
from src.embedding import generate_embedding, generate_embeddings_batch

logger = logging.getLogger(__name__)

# ── Prompts ─────────────────────────────────────────────────────

EXTRACTION_SYSTEM_PROMPT = """You are a precise memory extraction system. Analyze conversation turns and extract structured memories ABOUT THE USER (never about the assistant).

Extract these categories:
1. FACTS: Employment, company, job title, location, education, family, relationships, pets, age, name, hobbies, skills
2. PREFERENCES: Tools, languages, food, communication style, work habits, learning style
3. OPINIONS: Views on technology, approaches, methodologies, philosophies (capture nuance)
4. EVENTS: Things that happened, plans, milestones, deadlines, achievements
5. CORRECTIONS: When user corrects previous info ("actually", "I meant", "not X, Y", "sorry, I was wrong")

For each memory provide:
- type: one of [fact, preference, opinion, event, correction]
- key: Short dot-notation topic identifier. Use consistent naming:
  - employment.company, employment.role, employment.previous
  - location.city, location.country, location.previous
  - pet.name, pet.type
  - food.diet, food.allergy, food.preference
  - family.spouse, family.children
  - tech.language_preference, tech.framework_preference
  - communication.style
  - hobby.activity
- value: Clear, self-contained statement (should be understandable without context)
- confidence: 0.0-1.0
  - 1.0: Explicit, unambiguous statement ("I work at Google")
  - 0.8-0.9: Strong implication ("walking Biscuit" → has a pet named Biscuit)
  - 0.6-0.7: Weak implication or hedged statement ("I think I might try Python")
  - 0.5: Very uncertain

Rules:
- Extract IMPLICIT facts (e.g., "walking Biscuit this morning" → key: pet.name, value: "Has a pet named Biscuit")
- For CORRECTIONS, set type to "correction" and include what was corrected in the value
- Capture OPINION NUANCE ("TypeScript is great for big projects but overkill for scripts" → capture the full nuance)
- Do NOT extract facts about the assistant/AI
- Do NOT extract universal knowledge ("Python is a programming language")
- Do NOT extract transient conversational filler ("sure", "thanks", "okay")
- Each memory MUST be self-contained and understandable without conversation context

Respond ONLY with a valid JSON array. Example:
[
  {"type": "fact", "key": "employment.company", "value": "Works at Notion as a PM", "confidence": 1.0},
  {"type": "fact", "key": "location.city", "value": "Lives in Berlin, moved from NYC last month", "confidence": 1.0},
  {"type": "preference", "key": "communication.style", "value": "Prefers concise, direct answers", "confidence": 0.9}
]

If no user-specific memories to extract, return: []"""

CONFLICT_RESOLUTION_PROMPT = """You are a memory conflict resolver. Given an EXISTING memory and a NEW memory about the same or similar topic for the same user, determine their relationship.

Classify as exactly one of:
- SUPERSEDE: New info replaces old (user changed jobs, moved cities, changed diet, etc.)
- REFINE: New info adds nuance, updates, or evolves the old (opinion evolved, preference got more specific)
- DUPLICATE: Same information, no meaningful change
- UNRELATED: Despite similar key, these are about genuinely different things

IMPORTANT: Be sensitive to time-related changes. If someone says "I moved to X" or "I just started at Y", this SUPERSEDES the old location/employment.

Respond with ONLY valid JSON:
{"relationship": "SUPERSEDE", "reason": "brief explanation"}"""


# ── Client ──────────────────────────────────────────────────────

_client: Optional[AsyncOpenAI] = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


# ── Extraction ──────────────────────────────────────────────────


def _format_messages_for_extraction(messages: List[Dict[str, Any]]) -> str:
    """Format conversation messages into a readable string for the LLM."""
    parts = []
    for msg in messages:
        role = msg.get("role", "unknown").capitalize()
        content = msg.get("content", "")
        name = msg.get("name")
        if name:
            parts.append(f"{role} ({name}): {content}")
        else:
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


async def extract_memories_from_turn(
    messages: List[Dict[str, Any]],
    session_id: str,
    user_id: Optional[str],
) -> List[ExtractedMemory]:
    """
    Extract structured memories from a conversation turn using LLM.

    Args:
        messages: List of message dicts with role/content.
        session_id: The session this turn belongs to.
        user_id: The user ID (may be None).

    Returns:
        List of ExtractedMemory objects.
    """
    if not user_id:
        # Can't extract user-specific memories without a user_id
        return []

    conversation_text = _format_messages_for_extraction(messages)
    if not conversation_text.strip():
        return []

    try:
        client = _get_client()
        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract memories from this conversation turn:\n\n{conversation_text}"},
            ],
            temperature=0.1,  # Low temperature for consistent extraction
            max_tokens=2000,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)

        # Handle both array and {"memories": [...]} formats
        if isinstance(parsed, dict):
            memories_list = parsed.get("memories", parsed.get("results", []))
        elif isinstance(parsed, list):
            memories_list = parsed
        else:
            logger.warning("Unexpected extraction response format: %s", type(parsed))
            return []

        # Validate and convert to ExtractedMemory objects
        extracted = []
        for item in memories_list:
            try:
                mem = ExtractedMemory(
                    type=item.get("type", "fact"),
                    key=item.get("key", "unknown"),
                    value=item.get("value", ""),
                    confidence=float(item.get("confidence", 0.8)),
                )
                if mem.value.strip():
                    extracted.append(mem)
            except Exception as e:
                logger.warning("Skipping malformed extracted memory: %s — %s", item, e)

        logger.info(
            "Extracted %d memories from turn (session=%s, user=%s)",
            len(extracted), session_id, user_id,
        )
        return extracted

    except json.JSONDecodeError as e:
        logger.error("Failed to parse extraction response as JSON: %s", e)
        return []
    except Exception as e:
        logger.error("Memory extraction failed: %s", e)
        return []


# ── Conflict Resolution ────────────────────────────────────────


async def resolve_conflict(
    existing_value: str,
    existing_key: str,
    new_value: str,
    new_key: str,
) -> ConflictResolution:
    """
    Use LLM to determine the relationship between an existing and new memory.

    Returns one of: SUPERSEDE, REFINE, DUPLICATE, UNRELATED.
    """
    try:
        client = _get_client()
        prompt = (
            f"EXISTING memory (key: {existing_key}):\n\"{existing_value}\"\n\n"
            f"NEW memory (key: {new_key}):\n\"{new_value}\"\n\n"
            "What is the relationship?"
        )

        response = await client.chat.completions.create(
            model=settings.openai_model,
            messages=[
                {"role": "system", "content": CONFLICT_RESOLUTION_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=200,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        relationship = parsed.get("relationship", "UNRELATED").upper()

        try:
            return ConflictResolution(relationship)
        except ValueError:
            logger.warning("Unknown conflict resolution: %s, defaulting to UNRELATED", relationship)
            return ConflictResolution.UNRELATED

    except Exception as e:
        logger.error("Conflict resolution failed: %s — defaulting to SUPERSEDE for safety", e)
        # If we can't resolve, assume supersede (safer — new info takes priority)
        return ConflictResolution.SUPERSEDE


# ── Full Pipeline ───────────────────────────────────────────────


async def process_turn_extraction(
    turn_id: str,
    messages: List[Dict[str, Any]],
    session_id: str,
    user_id: Optional[str],
    pool,  # asyncpg.Pool
) -> List[str]:
    """
    Full extraction pipeline: extract memories, resolve conflicts, store results.

    Args:
        turn_id: UUID of the stored turn.
        messages: The conversation messages.
        session_id: Session identifier.
        user_id: User identifier.
        pool: asyncpg connection pool.

    Returns:
        List of created memory IDs.
    """
    if not user_id:
        return []

    # Step 1: Extract memories via LLM
    extracted = await extract_memories_from_turn(messages, session_id, user_id)
    if not extracted:
        return []

    created_ids = []

    # Step 2: For each extracted memory, check for conflicts and store
    for mem in extracted:
        try:
            memory_id = await _store_memory_with_conflict_check(
                mem, turn_id, session_id, user_id, pool
            )
            if memory_id:
                created_ids.append(memory_id)
        except Exception as e:
            logger.error("Failed to store memory (key=%s): %s", mem.key, e)

    logger.info(
        "Stored %d memories from turn %s (user=%s)",
        len(created_ids), turn_id, user_id,
    )
    return created_ids


async def _store_memory_with_conflict_check(
    mem: ExtractedMemory,
    turn_id: str,
    session_id: str,
    user_id: str,
    pool,
) -> Optional[str]:
    """
    Store a single memory, handling conflict resolution with existing memories.

    If an active memory with the same key exists for this user, resolve the
    conflict before storing.
    """
    async with pool.acquire() as conn:
        # Find existing active memories with similar keys
        existing = await conn.fetch(
            """
            SELECT id, key, value, type, confidence
            FROM memories
            WHERE user_id = $1
              AND active = TRUE
              AND (
                  key = $2
                  OR key LIKE $3
                  OR $2 LIKE key || '.%'
              )
            ORDER BY updated_at DESC
            LIMIT 5
            """,
            user_id,
            mem.key,
            mem.key.split(".")[0] + ".%",  # Match same top-level category
        )

        # Check for conflicts with each existing memory
        superseded_ids = []
        should_store = True

        for row in existing:
            # Only check memories with very similar keys
            existing_key = row["key"]
            existing_value = row["value"]

            # Quick check: exact same value means duplicate
            if existing_value.strip().lower() == mem.value.strip().lower():
                should_store = False
                break

            # Use LLM to resolve the conflict
            resolution = await resolve_conflict(
                existing_value=existing_value,
                existing_key=existing_key,
                new_value=mem.value,
                new_key=mem.key,
            )

            if resolution == ConflictResolution.DUPLICATE:
                should_store = False
                break
            elif resolution == ConflictResolution.SUPERSEDE:
                superseded_ids.append(str(row["id"]))
            elif resolution == ConflictResolution.REFINE:
                superseded_ids.append(str(row["id"]))
            elif resolution == ConflictResolution.UNRELATED:
                # Different topic, store independently
                pass

        if not should_store:
            logger.debug("Skipping duplicate memory: %s = %s", mem.key, mem.value)
            return None

        # Generate embedding for the memory
        embedding_text = f"{mem.key}: {mem.value}"
        embedding = await generate_embedding(embedding_text)

        # Store the new memory
        new_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        # Supersede old memories
        if superseded_ids:
            await conn.execute(
                """
                UPDATE memories
                SET active = FALSE, updated_at = $1
                WHERE id = ANY($2::uuid[])
                """,
                now,
                superseded_ids,
            )

        # Determine the supersedes pointer (most recent superseded memory)
        supersedes_id = superseded_ids[0] if superseded_ids else None

        await conn.execute(
            """
            INSERT INTO memories (id, user_id, type, key, value, confidence,
                                  source_session, source_turn, created_at,
                                  updated_at, supersedes, active, embedding)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
            """,
            uuid.UUID(new_id),
            user_id,
            mem.type,
            mem.key,
            mem.value,
            mem.confidence,
            session_id,
            uuid.UUID(turn_id),
            now,
            now,
            uuid.UUID(supersedes_id) if supersedes_id else None,
            True,
            embedding,
        )

        if superseded_ids:
            logger.info(
                "Memory %s supersedes %d old memories (key=%s)",
                new_id, len(superseded_ids), mem.key,
            )

        return new_id
