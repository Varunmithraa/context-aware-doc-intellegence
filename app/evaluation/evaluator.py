"""
Evaluation module — measures RAG pipeline quality against a test dataset.

Scoring methodology:
  - Keyword overlap score: for each Q&A pair, check what fraction of expected
    keywords appear in the generated answer (case-insensitive).
  - Overall accuracy: fraction of questions where score == 1.0 (all keywords hit).
  - Mean relevance score: average similarity score of the top retrieved chunk.

This is a lightweight heuristic — not a full NLU evaluation. For production,
consider using BERTScore, ROUGE, or an LLM-as-judge setup.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from app.evaluation.dataset import EVALUATION_DATASET, SAMPLE_DOCUMENT, QAPair
from app.services.retrieval import document_store, DocumentStore
from app.services.generation import generate_answer
from app.utils.logger import logger


@dataclass
class EvalResult:
    question: str
    expected_keywords: List[str]
    generated_answer: str
    keyword_score: float          # 0.0 – 1.0 fraction of keywords found
    top_chunk_similarity: float   # Similarity score of the best retrieved chunk
    keywords_found: List[str]
    keywords_missing: List[str]


@dataclass
class EvalReport:
    total_questions: int
    mean_keyword_score: float       # Average keyword coverage across all questions
    perfect_score_count: int        # Questions where all keywords were found
    accuracy: float                 # perfect_score_count / total_questions
    mean_top_similarity: float      # Average FAISS similarity of best retrieved chunk
    results: List[EvalResult] = field(default_factory=list)


def _keyword_score(answer: str, expected_keywords: List[str]) -> tuple:
    """
    Returns (score, found_list, missing_list).
    Score = fraction of keywords found in answer (case-insensitive).
    """
    answer_lower = answer.lower()
    found = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    missing = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    score = len(found) / len(expected_keywords) if expected_keywords else 1.0
    return score, found, missing


def run_evaluation(
    chunk_size: int = 500,
    top_k: int = 3,
    store: Optional[DocumentStore] = None,
) -> EvalReport:
    """
    Run the full evaluation pipeline on EVALUATION_DATASET.

    Steps:
      1. Ingest SAMPLE_DOCUMENT into a temporary document store
      2. For each Q&A pair, retrieve + generate an answer
      3. Score the answer by keyword overlap
      4. Aggregate results into an EvalReport

    Args:
        chunk_size: Chunk size used during ingestion.
        top_k: Number of chunks retrieved per query.
        store: Optional DocumentStore to use (defaults to global store).

    Returns:
        EvalReport with per-question results and aggregate metrics.
    """
    if store is None:
        store = document_store

    logger.info("=== Starting RAG Evaluation ===")

    # Ingest the sample document
    doc_id = store.add_document(
        text=SAMPLE_DOCUMENT,
        filename="eval_sample_doc.txt",
        chunk_size=chunk_size,
        overlap=50,
    )
    logger.info(f"Evaluation document ingested: doc_id={doc_id}")

    results: List[EvalResult] = []

    for i, pair in enumerate(EVALUATION_DATASET):
        logger.info(f"Evaluating Q{i+1}/{len(EVALUATION_DATASET)}: {pair.question[:60]}")

        # Retrieve chunks
        retrieved = store.search(doc_id=doc_id, query=pair.question, top_k=top_k)

        # Generate answer
        answer = generate_answer(pair.question, retrieved)

        # Score
        score, found, missing = _keyword_score(answer, pair.expected_keywords)

        top_sim = retrieved[0][1] if retrieved else 0.0

        results.append(EvalResult(
            question=pair.question,
            expected_keywords=pair.expected_keywords,
            generated_answer=answer,
            keyword_score=score,
            top_chunk_similarity=top_sim,
            keywords_found=found,
            keywords_missing=missing,
        ))

    # Cleanup eval document from store
    store.remove_document(doc_id)

    # Aggregate
    mean_kw = sum(r.keyword_score for r in results) / len(results)
    perfect = sum(1 for r in results if r.keyword_score == 1.0)
    mean_sim = sum(r.top_chunk_similarity for r in results) / len(results)

    report = EvalReport(
        total_questions=len(results),
        mean_keyword_score=round(mean_kw, 4),
        perfect_score_count=perfect,
        accuracy=round(perfect / len(results), 4),
        mean_top_similarity=round(mean_sim, 4),
        results=results,
    )

    logger.info(
        f"=== Evaluation Complete === "
        f"Accuracy: {report.accuracy:.1%} | "
        f"Mean Keyword Score: {report.mean_keyword_score:.3f} | "
        f"Mean Similarity: {report.mean_top_similarity:.3f}"
    )
    return report
