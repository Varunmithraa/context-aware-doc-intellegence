"""
Evaluation route — exposes the evaluation module via HTTP.

POST /evaluation/run  — run the full evaluation and return the report
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List

from app.evaluation.evaluator import run_evaluation, EvalReport, EvalResult
from app.utils.logger import logger

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


# --- Response models ---

class EvalResultResponse(BaseModel):
    question: str
    expected_keywords: List[str]
    generated_answer: str
    keyword_score: float
    top_chunk_similarity: float
    keywords_found: List[str]
    keywords_missing: List[str]

class EvalReportResponse(BaseModel):
    total_questions: int
    mean_keyword_score: float
    perfect_score_count: int
    accuracy: float
    mean_top_similarity: float
    results: List[EvalResultResponse]

class EvalRunRequest(BaseModel):
    chunk_size: int = Field(500, ge=50, le=2000, description="Chunk size for ingestion")
    top_k: int = Field(3, ge=1, le=10, description="Chunks to retrieve per query")


# --- Route ---

@router.post("/run", response_model=EvalReportResponse)
def run_eval(request: EvalRunRequest = EvalRunRequest()):
    """
    Run the built-in evaluation suite against the sample document.

    Returns per-question scores and aggregate metrics:
    - accuracy: fraction of questions where ALL expected keywords were found
    - mean_keyword_score: average keyword coverage (0.0 – 1.0)
    - mean_top_similarity: average FAISS similarity of best retrieved chunk
    """
    logger.info(f"Evaluation run requested (chunk_size={request.chunk_size}, top_k={request.top_k})")

    try:
        report = run_evaluation(chunk_size=request.chunk_size, top_k=request.top_k)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Evaluation error: {str(e)}")

    return EvalReportResponse(
        total_questions=report.total_questions,
        mean_keyword_score=report.mean_keyword_score,
        perfect_score_count=report.perfect_score_count,
        accuracy=report.accuracy,
        mean_top_similarity=report.mean_top_similarity,
        results=[
            EvalResultResponse(
                question=r.question,
                expected_keywords=r.expected_keywords,
                generated_answer=r.generated_answer,
                keyword_score=r.keyword_score,
                top_chunk_similarity=r.top_chunk_similarity,
                keywords_found=r.keywords_found,
                keywords_missing=r.keywords_missing,
            )
            for r in report.results
        ],
    )
