"""
Token counting utilities using tiktoken.
Uses cl100k_base encoding (GPT-4 / GPT-3.5-turbo compatible).
"""

import tiktoken

# Cache the encoding instance
_encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count the number of tokens in a text string."""
    if not text:
        return 0
    return len(_encoding.encode(text))


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text to fit within max_tokens."""
    if not text:
        return ""
    tokens = _encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    truncated_tokens = tokens[:max_tokens]
    return _encoding.decode(truncated_tokens)
