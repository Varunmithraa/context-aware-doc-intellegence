"""
Retrieval service — manages the FAISS vector store and performs similarity search.

Architecture:
  - Each uploaded document gets its own FAISS index (keyed by doc_id).
  - We use IndexFlatIP (inner product) which equals cosine similarity when
    vectors are L2-normalized (done in embedding.py).
  - Indexes are held in memory. For production, persist with index.save_to_file().

Design decision: Per-document indexes keep retrieval scoped to a single document,
which is the expected RAG pattern. A global index across documents would require
metadata filtering — add that if multi-document search is needed later.
"""

import uuid
from typing import Dict, List, Tuple

import faiss
import numpy as np

from app.services.embedding import embed_texts, get_embedding_dim
from app.utils.chunking import TextChunk, chunk_text
from app.utils.logger import logger


class DocumentStore:
    """Holds one FAISS index and its corresponding text chunks per document."""

    def __init__(self):
        # doc_id → {"index": faiss.Index, "chunks": List[TextChunk], "filename": str}
        self._store: Dict[str, dict] = {}

    def add_document(
        self,
        text: str,
        filename: str,
        chunk_size: int = 500,
        overlap: int = 50,
    ) -> str:
        """
        Chunk text, generate embeddings, and store in a new FAISS index.

        Returns:
            doc_id (str) — unique identifier for this document.
        """
        doc_id = str(uuid.uuid4())
        logger.info(f"Processing document '{filename}' → doc_id={doc_id}")

        # 1. Chunk the document
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise ValueError("Document is empty after text extraction.")

        # 2. Generate embeddings for all chunk texts
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts)  # shape: (n_chunks, dim)

        # 3. Build FAISS index
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner Product = cosine sim (normalized vecs)
        index.add(embeddings)

        self._store[doc_id] = {
            "index": index,
            "chunks": chunks,
            "filename": filename,
        }

        logger.info(
            f"Stored {len(chunks)} chunks for doc_id={doc_id} "
            f"(FAISS index dim={dim})"
        )
        return doc_id

    def search(
        self,
        doc_id: str,
        query: str,
        top_k: int = 3,
    ) -> List[Tuple[TextChunk, float]]:
        """
        Retrieve the top_k most relevant chunks for `query` from a document.

        Returns:
            List of (TextChunk, similarity_score) sorted by descending score.
        """
        if doc_id not in self._store:
            raise KeyError(f"Document '{doc_id}' not found in store.")

        entry = self._store[doc_id]
        index: faiss.IndexFlatIP = entry["index"]
        chunks: List[TextChunk] = entry["chunks"]

        # Embed the query (single vector)
        query_embedding = embed_texts([query])  # shape: (1, dim)

        k = min(top_k, len(chunks))
        scores, indices = index.search(query_embedding, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue  # FAISS returns -1 for empty slots
            results.append((chunks[idx], float(score)))

        logger.info(
            f"Retrieval for doc_id={doc_id}: top_{k} results "
            f"(scores: {[round(s, 3) for _, s in results]})"
        )
        return results

    def document_info(self, doc_id: str) -> dict:
        """Return metadata about a stored document."""
        if doc_id not in self._store:
            raise KeyError(f"Document '{doc_id}' not found.")
        entry = self._store[doc_id]
        return {
            "doc_id": doc_id,
            "filename": entry["filename"],
            "num_chunks": len(entry["chunks"]),
        }

    def list_documents(self) -> List[dict]:
        return [self.document_info(doc_id) for doc_id in self._store]

    def remove_document(self, doc_id: str) -> None:
        if doc_id in self._store:
            del self._store[doc_id]
            logger.info(f"Removed document doc_id={doc_id}")


# Global store instance — shared across the entire application
document_store = DocumentStore()
