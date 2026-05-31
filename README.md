# Memory Service for AI Agents

A production-quality memory service that ingests conversation turns, extracts structured knowledge, handles fact evolution, and answers recall queries with smart context assembly.

Built for the [Higgsfield AI Engineering Challenge](https://higgsfield-ai.notion.site/Higgsfield-AI-Engineering-Challenge).

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         Client / Eval Harness                    │
└───────────────────────────────┬──────────────────────────────────┘
                                │ HTTP (:8080)
┌───────────────────────────────▼──────────────────────────────────┐
│                        FastAPI Service                            │
│  ┌─────────┐  ┌──────────────┐  ┌──────────┐  ┌──────────────┐  │
│  │ /turns   │  │   /recall    │  │ /search  │  │ /users/...   │  │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘  └──────────────┘  │
│       │               │               │                           │
│  ┌────▼─────┐  ┌──────▼───────┐  ┌────▼─────┐                    │
│  │Extraction│  │Hybrid Recall │  │Structured│                    │
│  │Pipeline  │  │Pipeline      │  │Search    │                    │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘                    │
│       │               │               │                           │
│  ┌────▼───────────────▼───────────────▼─────┐                    │
│  │          Embedding Service (OpenAI)       │                    │
│  │        text-embedding-3-small (1536d)     │                    │
│  └──────────────────────┬────────────────────┘                    │
└─────────────────────────┼────────────────────────────────────────┘
                          │
┌─────────────────────────▼────────────────────────────────────────┐
│                  PostgreSQL 16 + pgvector                         │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐      │
│  │   turns       │  │  memories    │  │  HNSW + GIN        │      │
│  │  (raw data +  │  │ (structured  │  │  indexes           │      │
│  │   embeddings) │  │  knowledge)  │  │                    │      │
│  └──────────────┘  └──────────────┘  └────────────────────┘      │
└──────────────────────────────────────────────────────────────────┘
```

The service is a **monolith** — one FastAPI process with a PostgreSQL database. This keeps deployment simple (`docker compose up`) while providing all the capabilities needed: relational queries, full-text search, and vector similarity — all in one database.

**Request flow for `/turns`:** Client → FastAPI → Store turn with embedding → LLM extracts memories → Conflict resolution against existing memories → Store/supersede memories → Return 201.

**Request flow for `/recall`:** Client → FastAPI → Embed query → Parallel retrieval (semantic on memories + semantic on turns + FTS on turns) → RRF fusion → Priority-based context assembly under token budget → Return formatted context.

---

## Backing Store: PostgreSQL 16 + pgvector

**Why PostgreSQL?**

| Criterion | PostgreSQL | Dedicated Vector DB (Qdrant/Pinecone) | SQLite + FTS |
|-----------|-----------|---------------------------------------|--------------|
| Relational queries | ✅ Native | ❌ Separate DB needed | ✅ Limited |
| Full-text search | ✅ `ts_rank_cd` (BM25-like) | ❌ Not available | ✅ FTS5 |
| Vector similarity | ✅ pgvector HNSW | ✅ Optimized | ❌ Not native |
| ACID transactions | ✅ Full | ❌ Varies | ✅ Basic |
| Single dependency | ✅ One container | ❌ Multiple containers | ✅ No container |
| Persistence | ✅ Docker volume | ✅ Docker volume | ✅ File-based |

PostgreSQL with pgvector gives us **three retrieval modes in one database**: relational lookups (user facts), full-text search (keyword matching), and vector similarity (semantic search). No need for a separate vector database or search engine.

**Schema:**

- **`turns`** — Raw conversation data with embeddings and full-text search vectors
- **`memories`** — Extracted structured knowledge with type, key, value, confidence, provenance, and supersession chain

**Indexes:**
- HNSW indexes on embedding columns for sub-linear vector search
- GIN indexes on `tsvector` columns for full-text search
- B-tree indexes on `user_id`, `session_id`, `(user_id, active)` for fast lookups

---

## Extraction Pipeline

The extraction pipeline converts raw conversation turns into structured, queryable memories. It runs synchronously during `POST /turns` — no eventual consistency.

### What We Extract

| Type | Examples | How Detected |
|------|----------|-------------|
| **fact** | Employment, location, family, pets, education | Direct statements, implicit references |
| **preference** | Tools, languages, food, communication style | "I prefer...", "I like...", behavioral patterns |
| **opinion** | Views on technology, approaches | "I think...", evaluative statements |
| **event** | Milestones, plans, achievements | Past/future tense actions |
| **correction** | "Actually, I meant...", "Not X, Y" | Correction markers in text |

### How It Works

1. **LLM Extraction (GPT-4o-mini):** Each turn is sent to GPT-4o-mini with a structured extraction prompt. The model returns a JSON array of `{type, key, value, confidence}` objects. Low temperature (0.1) ensures consistent, deterministic extraction.

2. **Key-Based Conflict Detection:** For each extracted memory, we check existing active memories with the same or similar `key` (using dot-notation matching, e.g., `employment.company`).

3. **LLM Conflict Resolution:** When conflicts are found, a second LLM call classifies the relationship as SUPERSEDE, REFINE, DUPLICATE, or UNRELATED. This handles the nuance that simple string matching can't.

4. **Storage with Provenance:** Each memory tracks its `source_session`, `source_turn`, and optionally `supersedes` (pointer to the memory it replaced).

### Implicit Fact Extraction

The extraction prompt is specifically tuned for implicit facts:
- "Walking Biscuit this morning" → `{type: "fact", key: "pet.name", value: "Has a pet named Biscuit", confidence: 0.8}`
- "My wife thinks..." → `{type: "fact", key: "family.spouse", value: "Is married", confidence: 0.9}`

### What We Miss

- **Multi-turn inference:** If a fact requires connecting information across multiple separate turns, we may miss it during extraction (though `/recall` handles this via cross-turn retrieval).
- **Sarcasm/irony:** The LLM may occasionally take sarcastic statements literally.
- **Very subtle implications:** Extremely indirect references may be missed.

---

## Recall Strategy

The recall pipeline (`POST /recall`) is the primary signal endpoint. It uses a **hybrid retrieval strategy** to beat vanilla cosine-top-k.

### End-to-End Flow

```
Query → Embed → ┬→ Semantic Search (memories)  ──┐
                 ├→ Semantic Search (turns)     ──┤→ RRF Fusion → Context Assembly → Output
                 ├→ Full-Text Search (turns)    ──┘
                 └→ User Facts (direct lookup)  ────→ Priority 1 (always first)
```

### Why Hybrid?

| Query Type | Best Retrieval | Example |
|-----------|---------------|---------|
| Semantic | Embedding search | "What does the user think about work?" |
| Keyword-heavy | Full-text search | "What's their dog's name?" |
| Factual lookup | Direct DB query | "Where do they live?" |
| Multi-hop | Combined | "What city does the user with dog Biscuit live in?" |

Pure embedding search misses keyword-heavy queries. Pure keyword search misses semantic queries. Our hybrid approach handles both.

### Reciprocal Rank Fusion (RRF)

We merge results from semantic and full-text search using RRF:

```
RRF_score(item) = Σ 1/(k + rank_i) for each retrieval list containing the item
```

Items appearing in multiple retrieval lists get boosted. The constant `k=60` (from the original RRF paper) provides good score smoothing.

### Priority Logic Under Token Budget

When the token budget is tight, we make explicit triage decisions:

| Priority | Content | Rationale |
|----------|---------|-----------|
| 1 (highest) | Active user facts | Stable, high-value context. A frozen LLM needs these to avoid contradicting known info. |
| 2 | Query-relevant memories | Directly answers the agent's question. Ranked by RRF score. |
| 3 | Relevant past conversations | Provides broader context. May contain info not yet extracted as memories. |
| 4 (lowest) | Recent session context | Continuity within current session. Cut first when budget is tight. |

The `ContextAssembler` class tracks remaining tokens and adds sections in priority order. If a section doesn't fully fit, it adds as many items as the budget allows.

---

## Fact Evolution

### Contradiction Handling

```
Session 1: "I work at Stripe"  →  memory {key: "employment.company", value: "Works at Stripe", active: true}
Session 3: "Just started at Notion"  →  LLM detects SUPERSEDE
                                        →  Old memory: active=false
                                        →  New memory: {value: "Works at Notion", supersedes: old_id, active: true}
```

- **Detection:** When a new memory has the same key category as an existing active memory, the LLM classifier determines if it's a supersession.
- **Storage:** Old memory is marked `active=false` but NOT deleted. New memory gets a `supersedes` pointer.
- **Recall:** Only `active=true` memories appear in `/recall` context, with provenance notes ("previously at Stripe").
- **Inspection:** `/users/{user_id}/memories` returns ALL memories (active and superseded) showing the full evolution chain.

### Opinion Evolution

Opinions are trickier than facts — they evolve gradually rather than switching binary:

```
"I love TypeScript"  →  "TypeScript generics are annoying"  →  "TypeScript is fine for big projects but I'd use Python for scripts"
```

Our approach:
1. Each opinion evolution is classified as REFINE (not SUPERSEDE)
2. The new memory captures the full nuanced view
3. The old memory is superseded but preserved
4. The latest active memory reflects the current stance

This preserves the arc while ensuring `/recall` returns the most current opinion.

---

## Tradeoffs

| Optimized For | Gave Up |
|--------------|---------|
| **Extraction quality** (LLM-based) | `/turns` latency (1-3s per turn due to LLM calls) |
| **Single database** (PostgreSQL) | Dedicated vector DB performance at >1M vectors |
| **Synchronous correctness** | Could be faster with async extraction |
| **Hybrid retrieval** (semantic + FTS) | Complexity vs. single retrieval path |
| **Structured memories** with evolution | More complex extraction & conflict resolution logic |
| **Simplicity** (monolith) | Horizontal scalability (acceptable per spec §12) |

---

## Failure Modes

| Scenario | Behavior |
|----------|----------|
| **No data / cold session** | `/recall` returns `{"context": "", "citations": []}`. Never errors. |
| **OpenAI API unavailable** | Turn is stored without extraction. Service remains functional for recall of existing data. Memories queue for extraction on next successful turn (logged as warning). |
| **Missing API key** | Service starts, `/turns` stores raw data but skips extraction. Logged at ERROR level. |
| **Slow disk / DB** | Requests may time out but service doesn't crash. Health endpoint reflects unhealthy state. |
| **Malformed input** | Returns 422 (Pydantic validation) or 400 — never crashes. Unicode is handled safely. |
| **Oversized payloads** | Text is truncated for embedding (8000 char limit). Content is stored in full. |
| **Restart mid-write** | PostgreSQL ensures ACID — partial writes are rolled back. Data is consistent after restart. |

---

## Models Used

| Model | Purpose | Why |
|-------|---------|-----|
| **GPT-4o-mini** | Memory extraction, conflict resolution | Best cost/quality ratio for structured extraction. Fast enough for synchronous use. |
| **text-embedding-3-small** | Embedding generation (1536d) | Good quality-to-cost ratio. 1536 dimensions provide strong semantic representation. |

Both are accessed via the OpenAI API. The API key must be set in the `.env` file.

---

## How to Run

### Prerequisites
- Docker and Docker Compose
- OpenAI API key

### Quick Start

```bash
git clone <repo> memory-service
cd memory-service

# Set up environment
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

# Start the service
docker compose up -d

# Wait for health
until curl -sf http://localhost:8080/health; do sleep 1; done

# Smoke test
curl -X POST http://localhost:8080/turns \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "smoke-1",
    "user_id": "user-1",
    "messages": [
      {"role": "user", "content": "I just moved to Berlin from NYC last month."},
      {"role": "assistant", "content": "Berlin is great!"}
    ],
    "timestamp": "2025-03-15T10:30:00Z",
    "metadata": {}
  }'

curl -X POST http://localhost:8080/recall \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Where does this user live?",
    "session_id": "smoke-2",
    "user_id": "user-1",
    "max_tokens": 512
  }'

curl http://localhost:8080/users/user-1/memories | jq .
```

### Running Tests

```bash
# Start services
docker compose up -d

# Run tests inside the container
docker compose exec memory-service pytest tests/ -v

# Run just recall quality tests
docker compose exec memory-service pytest tests/test_recall_quality.py -v
```

### Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | (required) | OpenAI API key for extraction and embeddings |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model for extraction and conflict resolution |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `1536` | Embedding vector dimensions |
| `DATABASE_URL` | `postgresql://memory:memory@postgres:5432/memorydb` | PostgreSQL connection string |
| `MEMORY_AUTH_TOKEN` | (empty) | Optional Bearer token for auth |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## Cross-Session Knowledge Sharing

**Design decision:** Cross-session knowledge IS shared for the same `user_id`. This is intentional.

When a user interacts across multiple sessions, memories extracted from all sessions are associated with the `user_id`. This means:
- Session 1: User says "I work at Stripe" → stored as a user-level memory
- Session 2: `/recall` can access the "works at Stripe" memory
- Session 3: User says "I just joined Notion" → supersedes the Stripe memory across all sessions

This design reflects how human memory works — you don't forget things between conversations. If session isolation is needed, use different `user_id`s.

**Different users in different sessions are fully isolated** — no data bleeds between `user_id`s.

---

## Project Structure

```
memory-service/
├── README.md              # This file
├── CHANGELOG.md           # Iteration history
├── docker-compose.yml     # Service + PostgreSQL
├── Dockerfile             # Python 3.12 slim
├── .env.example           # Environment template
├── requirements.txt       # Python dependencies
├── src/
│   ├── __init__.py
│   ├── main.py            # FastAPI app + all endpoints
│   ├── config.py          # Pydantic settings
│   ├── database.py        # asyncpg connection pool + schema init
│   ├── schemas.py         # Request/response Pydantic models
│   ├── extraction.py      # LLM extraction + conflict resolution
│   ├── embedding.py       # OpenAI embedding generation
│   ├── recall.py          # Hybrid recall + context assembly
│   ├── search.py          # Structured search
│   └── tokenizer.py       # tiktoken token counting
├── tests/
│   ├── conftest.py        # Pytest fixtures
│   ├── test_contract.py   # Contract roundtrip tests
│   ├── test_malformed.py  # Bad input handling
│   ├── test_concurrent.py # Cross-session isolation
│   └── test_recall_quality.py  # Recall quality scoring
├── fixtures/
│   ├── conversations.json # Scripted test conversations
│   └── probes.json        # Recall probe queries
└── scripts/
    └── init_db.sql        # PostgreSQL schema
```
