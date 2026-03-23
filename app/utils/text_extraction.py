"""
Text extraction utilities for supported file types.

Supports:
  - PDF  → via PyMuPDF (fitz)
  - TXT  → plain read
  - MD   → treated as plain text

Design decision: PyMuPDF is preferred over pdfminer/pdfplumber because it's
faster and handles scanned-style PDFs more gracefully (though OCR is not included).
"""

import io
from pathlib import Path

import fitz  # PyMuPDF

from app.utils.logger import logger


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract all text from a PDF given its raw bytes."""
    text_parts = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            if text.strip():
                text_parts.append(text)
            logger.info(f"Extracted text from PDF page {page_num + 1}")
    return "\n".join(text_parts)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode plain text file with UTF-8 (fallback to latin-1)."""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        logger.warning("UTF-8 decode failed, falling back to latin-1")
        return file_bytes.decode("latin-1")


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Dispatch to the correct extractor based on file extension.
    Raises ValueError for unsupported types.
    """
    ext = Path(filename).suffix.lower()
    logger.info(f"Extracting text from '{filename}' (type: {ext})")

    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in (".txt", ".md"):
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Supported: .pdf, .txt, .md")
