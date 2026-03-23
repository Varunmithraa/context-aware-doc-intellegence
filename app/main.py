"""
Context-Aware Document Intelligence System
==========================================
FastAPI application entry point.

Mounts:
  /documents  — document upload and management
  /query      — RAG query endpoint
  /evaluation — built-in evaluation suite
  /health     — health check
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import documents, query, evaluation
from app.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown logic."""
    logger.info("Context-Aware Document Intelligence System starting up...")
    logger.info(f"Embedding backend : {os.getenv('EMBEDDING_BACKEND', 'sentence')}")
    logger.info(f"LLM backend       : {os.getenv('LLM_BACKEND', 'openai')}")
    yield
    logger.info("Application shutting down.")


app = FastAPI(
    title="Context-Aware Document Intelligence System",
    description=(
        "A production-style RAG system that lets you upload documents "
        "and ask questions answered strictly from the document content."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins in development; tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(documents.router)
app.include_router(query.router)
app.include_router(evaluation.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Simple liveness probe."""
    return {"status": "ok", "service": "context-aware-doc-intelligence"}


@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Context-Aware Document Intelligence System",
        "docs": "/docs",
        "redoc": "/redoc",
    }
