"""
Text chunking utilities.

Strategy: Fixed-size token-approximate chunks with overlap.

Design decisions:
  - "Tokens" are approximated as words (1 word ≈ 1.3 tokens on average).
    This avoids a hard tokenizer dependency while staying close to real token counts.
  - Overlap (default 10% of chunk_size) ensures that sentences split across chunk
    boundaries are still retrievable — important for coherent answers.
  - Chunks are tagged with their index so the API can return source references.
"""

from typing import List
from dataclasses import dataclass

from app.utils.logger import logger


@dataclass
class TextChunk:
    chunk_id: int       # 0-based index within the document
    text: str           # Raw chunk text
    word_count: int     # Number of words in this chunk


def _word_to_token_estimate(words: int) -> int:
    """Rough estimate: 1 word ≈ 1.3 tokens (English prose average)."""
    return int(words * 1.3)


def chunk_text(
    text: str,
    chunk_size: int = 500,   # target size in tokens
    overlap: int = 50,       # overlap in tokens between consecutive chunks
) -> List[TextChunk]:
    """
    Split `text` into overlapping chunks of approximately `chunk_size` tokens.

    Args:
        text: Raw document text.
        chunk_size: Target chunk size in tokens (approximate).
        overlap: Number of tokens to overlap between consecutive chunks.

    Returns:
        List of TextChunk objects.
    """
    if not text.strip():
        return []

    # Convert token targets to word targets
    words_per_chunk = max(1, int(chunk_size / 1.3))
    overlap_words = max(0, int(overlap / 1.3))

    words = text.split()
    chunks: List[TextChunk] = []
    start = 0
    chunk_id = 0

    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunk_words = words[start:end]
        chunk_text_str = " ".join(chunk_words)

        chunks.append(TextChunk(
            chunk_id=chunk_id,
            text=chunk_text_str,
            word_count=len(chunk_words),
        ))

        chunk_id += 1
        # Move forward by (chunk_size - overlap) to create sliding window
        step = max(1, words_per_chunk - overlap_words)
        start += step

    logger.info(
        f"Chunked document into {len(chunks)} chunks "
        f"(chunk_size≈{chunk_size} tokens, overlap≈{overlap} tokens)"
    )
    return chunks
