# Context-Aware Document Intelligence System

A production-style **Retrieval-Augmented Generation (RAG)** system built with FastAPI.
Upload any PDF or text document, ask questions, and get answers grounded strictly in the document content.

---

## Architecture

```
context-aware/
├── app/
│   ├── main.py                    # FastAPI app, middleware, router registration
│   ├── routes/
│   │   ├── documents.py           # Upload, list, delete documents
│   │   ├── query.py               # Core RAG query endpoint
│   │   └── evaluation.py         # Evaluation suite endpoint
│   ├── services/
│   │   ├── embedding.py           # Embedding generation (OpenAI or sentence-transformers)
│   │   ├── retrieval.py           # FAISS vector store + similarity search
│   │   └── generation.py         # LLM answer generation (GPT or mock)
│   ├── utils/
│   │   ├── text_extraction.py     # PDF / TXT text extraction (PyMuPDF)
│   │   ├── chunking.py            # Overlapping token-approximate chunking
│   │   ├── cache.py               # In-memory LRU query cache
│   │   └── logger.py             # Centralized structured logging
│   └── evaluation/
│       ├── dataset.py             # 16 Q&A pairs + sample document
│       └── evaluator.py          # Keyword overlap scoring + report generation
├── .env.example                   # Copy to .env and fill in your keys
├── requirements.txt
└── README.md
```

---

## RAG Pipeline Flow

```
User Question
     │
     ▼
┌─────────────────────────┐
│  1. Cache Lookup         │  → Return cached response if query seen before
└─────────────┬───────────┘
              │ miss
              ▼
┌─────────────────────────┐
│  2. Query Embedding      │  → embed_texts([query]) via OpenAI or sentence-transformers
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  3. FAISS Search         │  → IndexFlatIP (cosine sim) → top_k chunk indices + scores
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  4. Context Assembly     │  → Format retrieved chunks with relevance scores
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  5. LLM Generation       │  → System prompt enforces context-only answering
│   (GPT-4o-mini default)  │  → Returns "Not found in document" if not in context
└─────────────┬───────────┘
              ▼
┌─────────────────────────┐
│  6. Response             │  → answer + source_chunks + similarity scores
└─────────────────────────┘
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your OpenAI API key (or use mock/sentence-transformers)
```

### 3. Run the server

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. Open the interactive docs

Visit [http://localhost:8000/docs](http://localhost:8000/docs)

---

## API Reference

### Upload a document
```http
POST /documents/upload
Content-Type: multipart/form-data

file=<your_file.pdf>
chunk_size=500    (optional, default 500 tokens)
overlap=50        (optional, default 50 tokens)
```
Returns `doc_id` — use this in all subsequent requests.

### Ask a question
```http
POST /query/
Content-Type: application/json

{
  "doc_id": "<doc_id from upload>",
  "query": "What is the data privacy policy?",
  "top_k": 3
}
```

### Run evaluation
```http
POST /evaluation/run
Content-Type: application/json

{
  "chunk_size": 500,
  "top_k": 3
}
```

---

## Configuration

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_BACKEND` | `sentence` | `sentence` (local) or `openai` |
| `SENTENCE_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model name |
| `LLM_BACKEND` | `openai` | `openai` or `mock` (no API key) |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | GPT model for answer generation |
| `OPENAI_API_KEY` | *(required for openai backend)* | Your OpenAI API key |

---

## Design Decisions

### Chunk Size (default: 500 tokens)
500 tokens balances context richness vs. retrieval precision:
- Too small (< 100): Chunks lose context; answers feel incomplete.
- Too large (> 1000): Many irrelevant sentences dilute similarity scores.
- 500 tokens ≈ 2-3 paragraphs, which is the natural unit of an idea in most documents.

### Overlap (default: 50 tokens)
A 10% overlap (~1–2 sentences) prevents important sentences from being split
across chunk boundaries and lost. Without overlap, answers near chunk edges
become unretrievable.

### top_k (default: 3)
3 chunks ≈ 1000–1500 tokens of context — enough to answer most factual questions
without exceeding GPT-4o-mini's effective attention window for extraction tasks.
Increase to 5–7 for complex questions that span multiple sections.

### FAISS IndexFlatIP
We use inner product (dot product) as the similarity metric, which equals cosine
similarity when vectors are L2-normalized (done in `embedding.py`). This is exact
(brute force), not approximate — appropriate for documents with up to ~50K chunks.
For larger corpora, switch to `IndexIVFFlat` or `IndexHNSWFlat`.

### Sentence-transformers as default
`all-MiniLM-L6-v2` is 80MB, runs on CPU in < 50ms per query, and requires no
API key. OpenAI embeddings offer higher quality on out-of-domain text but add
latency, cost, and privacy concerns.

---

## Evaluation Methodology

The built-in evaluator runs 16 questions against a synthetic "AI Policy" document:

- **Keyword overlap score**: For each answer, check what fraction of expected
  keywords appear (case-insensitive). Score of 1.0 = all keywords present.
- **Accuracy**: Fraction of questions where score == 1.0 (all keywords hit).
- **Mean top similarity**: Average FAISS cosine similarity of the best retrieved chunk.

This is a lightweight heuristic. For production evaluation, consider:
- ROUGE-L (recall of n-grams)
- BERTScore (semantic similarity)
- LLM-as-judge (ask GPT to rate answer quality)

---

## Limitations & Future Improvements

| Limitation | Improvement |
|---|---|
| In-memory FAISS index (lost on restart) | Persist with `faiss.write_index()` / SQLite metadata |
| No multi-document search | Add per-document metadata filtering in FAISS |
| Approximate token counting (word-based) | Integrate `tiktoken` for exact GPT token counts |
| No streaming responses | Use FastAPI `StreamingResponse` + OpenAI streaming |
| No auth/rate limiting | Add API key middleware and Redis rate limiting |
| CPU-only FAISS | Use `faiss-gpu` for large corpora |
| No OCR support | Add Tesseract OCR for scanned PDFs |
| Single-node cache | Replace in-memory cache with Redis |
| Evaluation uses keyword matching | Add BERTScore or LLM-as-judge evaluation |
