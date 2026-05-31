-- Memory Service Database Schema
-- PostgreSQL 16 + pgvector

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ── Turns table ────────────────────────────────────────────────
-- Stores raw conversation turns with embeddings for semantic search
CREATE TABLE IF NOT EXISTS turns (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      VARCHAR(255) NOT NULL,
    user_id         VARCHAR(255),
    messages        JSONB NOT NULL,
    timestamp       TIMESTAMPTZ NOT NULL,
    metadata        JSONB DEFAULT '{}',
    content_text    TEXT NOT NULL DEFAULT '',
    embedding       vector(1536),
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Indexes for turns
CREATE INDEX IF NOT EXISTS idx_turns_session_id ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_user_id ON turns(user_id);
CREATE INDEX IF NOT EXISTS idx_turns_timestamp ON turns(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_turns_fts ON turns USING gin(to_tsvector('english', content_text));

-- ── Memories table ─────────────────────────────────────────────
-- Stores extracted structured knowledge with fact evolution support
CREATE TABLE IF NOT EXISTS memories (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         VARCHAR(255) NOT NULL,
    type            VARCHAR(50) NOT NULL,  -- fact, preference, opinion, event, correction
    key             VARCHAR(500) NOT NULL,  -- topic identifier (e.g. "employment.company")
    value           TEXT NOT NULL,
    confidence      FLOAT DEFAULT 1.0 CHECK (confidence >= 0 AND confidence <= 1),
    source_session  VARCHAR(255) NOT NULL,
    source_turn     UUID REFERENCES turns(id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW(),
    supersedes      UUID REFERENCES memories(id) ON DELETE SET NULL,
    active          BOOLEAN DEFAULT TRUE,
    embedding       vector(1536)
);

-- Indexes for memories
CREATE INDEX IF NOT EXISTS idx_memories_user_id ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_memories_user_active ON memories(user_id, active);
CREATE INDEX IF NOT EXISTS idx_memories_user_key ON memories(user_id, key);
CREATE INDEX IF NOT EXISTS idx_memories_source_session ON memories(source_session);
CREATE INDEX IF NOT EXISTS idx_memories_source_turn ON memories(source_turn);
