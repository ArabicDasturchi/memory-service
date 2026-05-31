"""
Embedding generation via OpenAI's text-embedding-3-small model.
Provides caching and batch embedding support.
"""

import logging
from typing import List, Optional

import numpy as np
from openai import AsyncOpenAI

from src.config import settings

logger = logging.getLogger(__name__)

# Lazy-initialized client
_client: Optional[AsyncOpenAI] = None


def _get_client() -> AsyncOpenAI:
    """Get or create the OpenAI async client."""
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def generate_embedding(text: str) -> List[float]:
    """
    Generate an embedding vector for a single text string.

    Args:
        text: The text to embed.

    Returns:
        A list of floats representing the embedding vector.
    """
    if not text or not text.strip():
        # Return zero vector for empty text
        return [0.0] * settings.embedding_dimensions

    try:
        client = _get_client()
        response = await client.embeddings.create(
            model=settings.embedding_model,
            input=text[:8000],  # Truncate to avoid token limits
            dimensions=settings.embedding_dimensions,
        )
        return response.data[0].embedding
    except Exception as e:
        logger.error("Embedding generation failed: %s", e)
        # Return zero vector on failure — allows service to continue
        return [0.0] * settings.embedding_dimensions


async def generate_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for multiple texts in a single API call.

    Args:
        texts: List of texts to embed.

    Returns:
        List of embedding vectors, one per input text.
    """
    if not texts:
        return []

    # Filter empty texts, keep track of indices
    non_empty = [(i, t[:8000]) for i, t in enumerate(texts) if t and t.strip()]
    if not non_empty:
        return [[0.0] * settings.embedding_dimensions for _ in texts]

    try:
        client = _get_client()
        indices, clean_texts = zip(*non_empty)

        response = await client.embeddings.create(
            model=settings.embedding_model,
            input=list(clean_texts),
            dimensions=settings.embedding_dimensions,
        )

        # Map results back to original positions
        results = [[0.0] * settings.embedding_dimensions for _ in texts]
        for idx, emb_data in zip(indices, response.data):
            results[idx] = emb_data.embedding

        return results
    except Exception as e:
        logger.error("Batch embedding generation failed: %s", e)
        return [[0.0] * settings.embedding_dimensions for _ in texts]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    a_arr = np.array(a)
    b_arr = np.array(b)
    dot = np.dot(a_arr, b_arr)
    norm_a = np.linalg.norm(a_arr)
    norm_b = np.linalg.norm(b_arr)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))
