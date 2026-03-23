"""
Generation service — produces answers from retrieved context using an LLM.

Strict RAG constraint:
  The system prompt explicitly tells the LLM to answer ONLY from the provided
  context. If the answer is not present, it must return the exact phrase
  "Not found in document". This prevents hallucination.

Supported backends (LLM_BACKEND env var):
  - "openai"  → OpenAI Chat Completions (GPT-4o-mini by default)
  - "mock"    → Returns a deterministic mock response (useful for testing without API keys)
"""

import os
from typing import List, Tuple

from app.utils.chunking import TextChunk
from app.utils.logger import logger

LLM_BACKEND = os.getenv("LLM_BACKEND", "openai").lower()
OPENAI_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

# Injected into every request — enforces context-only answering
SYSTEM_PROMPT = """You are a document question-answering assistant.
Answer the user's question using ONLY the provided context excerpts below.
Rules:
1. If the answer is clearly present in the context, provide it concisely.
2. If the answer is NOT present in the context, respond with exactly: "Not found in document"
3. Do not use any outside knowledge. Do not speculate or guess.
4. Cite which context excerpt supports your answer when possible."""

_openai_client = None


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        import openai
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        _openai_client = openai.OpenAI(api_key=api_key)
        logger.info("OpenAI client initialized for generation")
    return _openai_client


def generate_answer(
    query: str,
    retrieved_chunks: List[Tuple[TextChunk, float]],
) -> str:
    """
    Generate an answer for `query` using only the retrieved context chunks.

    Args:
        query: The user's question.
        retrieved_chunks: List of (TextChunk, score) from retrieval.

    Returns:
        The LLM's answer string.
    """
    if not retrieved_chunks:
        return "Not found in document"

    # Build the context block shown to the LLM
    context_parts = []
    for i, (chunk, score) in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"[Excerpt {i} | relevance={score:.3f}]\n{chunk.text}")
    context_block = "\n\n---\n\n".join(context_parts)

    user_message = f"""Context:
{context_block}

Question: {query}

Answer:"""

    logger.info(f"Generating answer via '{LLM_BACKEND}' for query: '{query[:60]}...'")

    if LLM_BACKEND == "mock":
        return _mock_generate(query, retrieved_chunks)
    else:
        return _openai_generate(user_message)


def _openai_generate(user_message: str) -> str:
    client = _get_openai_client()
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,        # Deterministic — we want factual answers
        max_tokens=512,
    )
    answer = response.choices[0].message.content.strip()
    logger.info(f"LLM response received ({len(answer)} chars)")
    return answer


def _mock_generate(query: str, chunks: List[Tuple[TextChunk, float]]) -> str:
    """
    Mock LLM for testing without API keys.
    Returns the highest-scoring chunk's text as the 'answer'.
    """
    best_chunk, best_score = chunks[0]
    return (
        f"[MOCK ANSWER — no LLM called]\n"
        f"Best matching chunk (score={best_score:.3f}):\n{best_chunk.text[:300]}..."
    )
