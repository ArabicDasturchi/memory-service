"""
Pydantic schemas for request/response validation.
Defines the HTTP contract types per the Higgsfield spec.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


# ── Message & Turn ──────────────────────────────────────────────


class MessageRole(str, Enum):
    user = "user"
    assistant = "assistant"
    tool = "tool"
    system = "system"


class Message(BaseModel):
    role: MessageRole
    content: str
    name: Optional[str] = None


class TurnRequest(BaseModel):
    session_id: str
    user_id: Optional[str] = None
    messages: List[Message]
    timestamp: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TurnResponse(BaseModel):
    id: str


# ── Recall ──────────────────────────────────────────────────────


class RecallRequest(BaseModel):
    query: str
    session_id: str
    user_id: Optional[str] = None
    max_tokens: int = 1024


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallResponse(BaseModel):
    context: str
    citations: List[Citation]


# ── Search ──────────────────────────────────────────────────────


class SearchRequest(BaseModel):
    query: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    limit: int = 10


class SearchResult(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: List[SearchResult]


# ── Memory ──────────────────────────────────────────────────────


class MemoryType(str, Enum):
    fact = "fact"
    preference = "preference"
    opinion = "opinion"
    event = "event"
    correction = "correction"


class MemoryOut(BaseModel):
    id: str
    type: str
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: str
    updated_at: str
    supersedes: Optional[str] = None
    active: bool


class MemoriesResponse(BaseModel):
    memories: List[MemoryOut]


# ── Internal types (not in HTTP contract) ───────────────────────


class ExtractedMemory(BaseModel):
    """A single memory extracted from a conversation turn by the LLM."""

    type: str  # fact, preference, opinion, event, correction
    key: str  # topic identifier, e.g. "employment.company"
    value: str  # the memory content
    confidence: float = 1.0


class ConflictResolution(str, Enum):
    SUPERSEDE = "SUPERSEDE"
    REFINE = "REFINE"
    DUPLICATE = "DUPLICATE"
    UNRELATED = "UNRELATED"
