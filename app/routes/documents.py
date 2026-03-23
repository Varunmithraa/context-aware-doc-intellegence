"""
Document management routes.

POST /documents/upload  — upload a PDF or TXT file, returns doc_id
GET  /documents/        — list all ingested documents
GET  /documents/{doc_id} — get info about a specific document
DELETE /documents/{doc_id} — remove a document from the store
"""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from typing import List, Optional

from app.services.retrieval import document_store
from app.utils.text_extraction import extract_text
from app.utils.logger import logger

router = APIRouter(prefix="/documents", tags=["Documents"])

# --- Response models ---

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    message: str

class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int


# --- Routes ---

@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(..., description="PDF or TXT document to index"),
    chunk_size: int = Form(500, description="Target chunk size in tokens"),
    overlap: int = Form(50, description="Overlap between consecutive chunks in tokens"),
):
    """
    Upload a document and ingest it into the vector store.

    - Extracts text from the file
    - Splits into overlapping chunks
    - Generates embeddings and stores them in FAISS
    """
    allowed_types = {"application/pdf", "text/plain", "text/markdown"}
    allowed_extensions = {".pdf", ".txt", ".md"}

    from pathlib import Path
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_extensions}",
        )

    logger.info(f"Received upload: '{file.filename}' ({file.content_type})")

    file_bytes = await file.read()
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Extract text
    try:
        text = extract_text(file_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract any text from the document.")

    # Ingest into vector store
    try:
        doc_id = document_store.add_document(
            text=text,
            filename=file.filename,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    except Exception as e:
        logger.error(f"Failed to ingest document: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    info = document_store.document_info(doc_id)
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        num_chunks=info["num_chunks"],
        message="Document ingested successfully.",
    )


@router.get("/", response_model=List[DocumentInfo])
def list_documents():
    """List all documents currently in the vector store."""
    return document_store.list_documents()


@router.get("/{doc_id}", response_model=DocumentInfo)
def get_document(doc_id: str):
    """Get metadata for a specific document."""
    try:
        return document_store.document_info(doc_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")


@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    """Remove a document and its FAISS index from memory."""
    try:
        document_store.remove_document(doc_id)
        return {"message": f"Document '{doc_id}' removed successfully."}
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
