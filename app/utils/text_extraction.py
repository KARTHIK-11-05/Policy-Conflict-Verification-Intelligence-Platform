"""
Text extraction utilities: PyPDF2 (primary) → Tesseract OCR (fallback).
"""

import io
from pathlib import Path

from app.core.logging import get_logger

logger = get_logger(__name__)


def extract_text_pypdf2(file_path: str) -> tuple[str, str]:
    """
    Extract text from a PDF using PyPDF2.
    Returns (text, method_name).
    """
    try:
        import PyPDF2  # noqa: N813

        text_parts: list[str] = []
        with open(file_path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text_parts.append(page_text)

        full_text = "\n".join(text_parts).strip()
        if len(full_text) < 50:
            raise ValueError("extracted text too short — likely scanned PDF")

        logger.info("text_extracted_pypdf2", path=file_path, chars=len(full_text))
        return full_text, "pypdf2"

    except Exception as exc:
        logger.warning("pypdf2_failed", path=file_path, error=str(exc))
        raise


def extract_text_tesseract(file_path: str) -> tuple[str, str]:
    """
    Extract text from a scanned PDF using pdf2image + pytesseract.
    Returns (text, method_name).
    """
    try:
        from pdf2image import convert_from_path
        import pytesseract

        images = convert_from_path(file_path, dpi=300)
        pages: list[str] = []
        for img in images:
            pages.append(pytesseract.image_to_string(img, lang="eng"))

        full_text = "\n".join(pages).strip()
        logger.info("text_extracted_tesseract", path=file_path, chars=len(full_text))
        return full_text, "tesseract"

    except Exception as exc:
        logger.error("tesseract_failed", path=file_path, error=str(exc))
        raise


def extract_text_from_file(file_path: str, mime_type: str | None = None) -> tuple[str, str]:
    """
    Try primary extractor, fall back to OCR on failure.
    Returns (text, method_used).
    """
    suffix = Path(file_path).suffix.lower()

    if suffix == ".txt":
        text = Path(file_path).read_text(encoding="utf-8", errors="replace")
        return text, "plaintext"

    # PDF: try PyPDF2 first, then OCR
    try:
        return extract_text_pypdf2(file_path)
    except Exception:
        logger.info("falling_back_to_tesseract", path=file_path)
        return extract_text_tesseract(file_path)
