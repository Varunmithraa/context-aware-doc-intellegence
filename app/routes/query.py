"""
Query routes — the core RAG endpoint.

POST /query/  — ask a question against a specific document

Pipeline:
  1. Check cache (key = doc_id + query + top_k)
  2. Embed query → FAISS similarity search → retrieve top_k chunks
  3. Pass chunks to LLM with strict context-only prompt
  4. Return answer + source chunks + cache status
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from app.services.retrieval import document_store
from app.services.generation import generate_answer
from app.utils.cache import query_cache
from app.utils.logger import logger

router = APIRouter(prefix="/query", tags=["Query"])


# --- Request / Response models ---

class QueryRequest(BaseModel):
    doc_id: str = Field(..., description="Document ID returned from /documents/upload")
    query: str = Field(..., min_length=3, description="Question to ask about the document")
    top_k: int = Field(3, ge=1, le=20, description="Number of chunks to retrieve")

class SourceChunk(BaseModel):
    chunk_id: int
    text: str
    similarity_score: float

class QueryResponse(BaseModel):
    query: str
    answer: str
    source_chunks: List[SourceChunk]
    from_cache: bool


# --- Route ---

@router.post("/", response_model=QueryResponse)
def query_document(request: QueryRequest):
    """
    Ask a question about an uploaded document using RAG.

    - Retrieves the most relevant chunks via FAISS
    - Passes them to the LLM with a strict context-only prompt
    - Returns the answer and the source chunks used
    """
    # Validate doc exists
    try:
        document_store.document_info(request.doc_id)
    except KeyError:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{request.doc_id}' not found. Upload it first.",
        )

    # Check cache
    cached = query_cache.get(request.query, request.doc_id, request.top_k)
    if cached is not None:
        return QueryResponse(**cached, from_cache=True)

    # Retrieve relevant chunks
    try:
        results = document_store.search(
            doc_id=request.doc_id,
            query=request.query,
            top_k=request.top_k,
        )
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")

    # Generate answer
    try:
        answer = generate_answer(request.query, results)
    except Exception as e:
        logger.error(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {str(e)}")

    # Build source chunk list for response
    source_chunks = [
        SourceChunk(
            chunk_id=chunk.chunk_id,
            text=chunk.text,
            similarity_score=round(score, 4),
        )
        for chunk, score in results
    ]

    response_data = {
        "query": request.query,
        "answer": answer,
        "source_chunks": [sc.dict() for sc in source_chunks],
    }

    # Store in cache
    query_cache.set(request.query, request.doc_id, request.top_k, response_data)

    return QueryResponse(**response_data, from_cache=False)
