# CHANGELOG

All notable design iterations for the Memory Service.

---

## v5 — Context Assembly Priority Logic and Token Budget (2025-04-15)

**What changed:** Implemented a `ContextAssembler` class with explicit priority-based section ordering and per-item token counting using tiktoken (cl100k_base encoding).

**Why:** Early versions stuffed everything into context without prioritization. When `max_tokens` was tight (e.g., 256), the response was either truncated mid-sentence or missing critical facts. Needed explicit triage logic.

**Priority order:**
1. Active user facts (always first — stable, high-value)
2. Query-relevant memories (ranked by RRF score)
3. Relevant past conversation snippets
4. Recent session context (lowest priority — cut first)

**Result:** Context quality improved significantly for tight budgets. With `max_tokens=256`, the system now reliably includes the most important facts and query-relevant memories. Previously it was including random recent turns instead of critical facts. The assembler adds sections in priority order, fitting as many items as the budget allows per section before moving to the next.

**Tradeoff:** Slightly more computation for token counting per item, but the cost is negligible compared to LLM calls.

---

## v4 — Fact Evolution with LLM-Based Conflict Resolution (2025-04-12)

**What changed:** Added a two-stage conflict resolution pipeline: (1) detect existing memories with the same key category, (2) use GPT-4o-mini to classify the relationship as SUPERSEDE, REFINE, DUPLICATE, or UNRELATED.

**Why:** Rule-based conflict detection (string matching on key + value) was too brittle. It couldn't distinguish between:
- "I work at Stripe" → "I just started at Notion" (SUPERSEDE)
- "I love TypeScript" → "TypeScript generics are annoying" (REFINE)
- "I work at Stripe" → "I work at Stripe" (DUPLICATE)
- "My dog Biscuit" → "I love biscuits for breakfast" (UNRELATED — same word, different topic)

**Result:** Fact evolution tests pass. "Works at Notion" correctly supersedes "Works at Stripe". The `/users/{user_id}/memories` endpoint shows the full supersession chain. Opinion evolution ("love TS" → "TS generics are annoying" → "Python for scripts") produces a clean arc with each step superseding the previous while preserving history.

**Next:** The conflict resolution adds an extra LLM call per conflicting memory. For users with many memories on similar topics, this could add up. Future optimization: batch conflict resolution or embed-based pre-filtering to reduce LLM calls.

---

## v3 — Hybrid Retrieval with Reciprocal Rank Fusion (2025-04-08)

**What changed:** Added BM25-like full-text search (PostgreSQL `ts_rank_cd`) alongside embedding search and fused results with Reciprocal Rank Fusion (RRF, k=60).

**Why:** Pure embedding search was missing keyword-heavy queries like "what's their dog's name?" where exact token match matters more than semantic similarity. Noticed this in the recall quality fixture — probes 3, 4, and 5 were all keyword-dependent. The embedding for "dog's name" has high similarity to many pet-related contexts, but FTS directly matches "Biscuit" and "dog".

**Result:** Self-eval recall improved from 5/8 to 7/8 expected facts found. Keyword queries now reliably surface exact matches. Semantic queries still work well because RRF combines both rankings. Items appearing in both retrieval lists get boosted scores.

**Latency impact:** ~30ms increase due to parallel FTS query. Acceptable given the quality improvement.

**Next:** Need to add fact evolution handling — "Moved to Berlin" and "lives in SF" both come back as active. Need supersession logic.

---

## v2 — Structured Memory Extraction via LLM (2025-04-05)

**What changed:** Replaced rule-based regex extraction with GPT-4o-mini structured extraction. The LLM receives conversation text and returns a JSON array of `{type, key, value, confidence}` objects.

**Why:** Rule-based extraction (regex for "I work at X", "I live in Y") was:
- Fragile: missed paraphrases ("just started at Notion" didn't match "I work at" pattern)
- Incomplete: couldn't handle implicit facts ("walking Biscuit" → has a pet)
- Language-dependent: hard to extend to new patterns

**Result:** Extraction coverage jumped dramatically:
- Before: 3/10 test facts extracted (only explicit "I work/live/like" patterns)
- After: 9/10 test facts extracted (including implicit facts, preferences, opinions)

Confidence scoring also improved — explicit statements get 1.0, implications get 0.7-0.9.

**Tradeoff:** Added ~1-2s latency per `/turns` call due to LLM round-trip. Acceptable within the 60-second timeout. Cost is ~$0.001 per turn with GPT-4o-mini.

**Next:** Memories are being extracted but there's no deduplication or conflict handling. Multiple turns about the same topic create duplicate memories.

---

## v1 — Initial Architecture: PostgreSQL + pgvector + FastAPI (2025-04-01)

**What changed:** Initial project setup with:
- FastAPI service with all 7 contract endpoints
- PostgreSQL 16 with pgvector for combined relational + vector storage
- asyncpg for direct async database access (no ORM overhead)
- OpenAI text-embedding-3-small for embeddings
- Basic cosine similarity search for recall

**Why PostgreSQL over alternatives:**
- Qdrant/Pinecone: Would need a separate relational DB for structured memory data anyway. Two databases = more complexity.
- SQLite + FTS: No native vector similarity. Would need an external embedding index.
- Redis: No durable relational storage. Good for caching, not primary store.
- PostgreSQL: Relational queries + full-text search + vector similarity in ONE database. Single Docker container, simple backup, ACID transactions.

**Result:** Smoke test passes. Basic turn ingestion and recall work. Turns stored with embeddings. Cosine similarity recall returns relevant turns. Endpoint shapes match the contract.

**Limitations found:**
- Recall is vanilla cosine-top-k — misses keyword queries
- No extraction — "memories" are just raw turn text
- No fact evolution — everything is append-only
- Context assembly has no priority logic

**Next:** Build the extraction pipeline to turn raw turns into structured memories.
