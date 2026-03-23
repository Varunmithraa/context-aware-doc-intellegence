"""
Embedding service — generates vector embeddings for text chunks.

Supports two backends (configured via EMBEDDING_BACKEND env var):
  - "openai"       → OpenAI text-embedding-3-small  (requires OPENAI_API_KEY)
  - "sentence"     → sentence-transformers/all-MiniLM-L6-v2  (local, no API key)

Design decision: sentence-transformers is the default because it works offline
and is free. Switch to OpenAI for better quality on domain-specific documents.
"""

import os
from typing import List

import numpy as np

from app.utils.logger import logger

# Read backend from environment; default to sentence-transformers
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence").lower()
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# Lazy-loaded model instances (initialized on first use)
_sentence_model = None
_openai_client = None


def _get_sentence_model():
    """Load sentence-transformers model once and cache it."""
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer
        model_name = os.getenv("SENTENCE_MODEL", "all-MiniLM-L6-v2")
        logger.info(f"Loading sentence-transformers model: {model_name}")
        _sentence_model = SentenceTransformer(model_name)
    return _sentence_model


def _get_openai_client():
    """Initialize OpenAI client once and cache it."""
    global _openai_client
    if _openai_client is None:
        import openai
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        _openai_client = openai.OpenAI(api_key=api_key)
        logger.info("OpenAI client initialized for embeddings")
    return _openai_client


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings for a list of text strings.

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    if not texts:
        return np.array([])

    logger.info(f"Generating embeddings for {len(texts)} texts via '{EMBEDDING_BACKEND}'")

    if EMBEDDING_BACKEND == "openai":
        return _embed_openai(texts)
    else:
        return _embed_sentence_transformers(texts)


def _embed_sentence_transformers(texts: List[str]) -> np.ndarray:
    model = _get_sentence_model()
    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embeddings, dtype=np.float32)


def _embed_openai(texts: List[str]) -> np.ndarray:
    client = _get_openai_client()
    # OpenAI API accepts up to 2048 texts per batch; we chunk if needed
    all_embeddings = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        response = client.embeddings.create(
            input=batch,
            model=OPENAI_EMBEDDING_MODEL,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    arr = np.array(all_embeddings, dtype=np.float32)
    # Normalize for cosine similarity (FAISS IndexFlatIP = dot product on unit vecs)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    arr = arr / np.where(norms == 0, 1, norms)
    return arr


def get_embedding_dim() -> int:
    """Return the dimension of embeddings produced by the current backend."""
    if EMBEDDING_BACKEND == "openai":
        # text-embedding-3-small = 1536 dims
        return int(os.getenv("OPENAI_EMBEDDING_DIM", "1536"))
    else:
        model = _get_sentence_model()
        return model.get_sentence_embedding_dimension()
