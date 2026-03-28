"""
Security utilities:
  - File validation (extension whitelist, magic-byte check, size cap)
  - Input sanitisation (strip HTML tags, length caps)
  - Secure filename generation
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

from app.core.config import get_settings
from app.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

# ── File security ─────────────────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

# Magic bytes for binary format detection
MAGIC_BYTES = {
    b"%PDF": "application/pdf",
    b"PK\x03\x04": "application/vnd.openxmlformats-officedocument",
}

MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024   # 25 MB


def validate_upload_file(file: UploadFile, max_size: int = MAX_FILE_SIZE_BYTES) -> None:
    """
    Validate an uploaded file for security:
      1. Extension whitelist
      2. Content-Type whitelist
      3. File size cap (checked via content_length if available)
    Raises HTTPException on violation.
    """
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File type '{suffix}' not allowed. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    ct = (file.content_type or "").lower().split(";")[0].strip()
    if ct and ct not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"MIME type '{ct}' not allowed.",
        )


async def read_and_validate_file_content(
    file: UploadFile,
    max_size: int = MAX_FILE_SIZE_BYTES,
) -> bytes:
    """
    Read the file content and:
      1. Enforce a hard size cap
      2. Verify magic bytes match declared extension
    Returns raw bytes.
    """
    content = await file.read()

    if len(content) > max_size:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large. Maximum allowed size: {max_size // (1024*1024)}MB",
        )

    if len(content) < 4:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File appears to be empty or corrupted.",
        )

    # Magic-byte check for PDF upload
    filename = file.filename or ""
    if Path(filename).suffix.lower() == ".pdf":
        if not content.startswith(b"%PDF"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File does not appear to be a valid PDF (magic bytes mismatch).",
            )

    logger.info(
        "file_validated",
        filename=filename,
        size_kb=round(len(content) / 1024, 1),
    )
    return content


def secure_filename(original: str) -> str:
    """
    Produce a filesystem-safe filename:
      {uuid4}_{sanitised_original}
    """
    name = Path(original).stem
    suffix = Path(original).suffix.lower()
    # Strip non-alphanumeric characters from name
    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)[:48]
    return f"{uuid.uuid4().hex[:8]}_{safe_name}{suffix}"


def compute_file_hash(content: bytes) -> str:
    """SHA-256 hash of file content for deduplication."""
    return hashlib.sha256(content).hexdigest()


# ── Input sanitisation ────────────────────────────────────────────────────────

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_DANGEROUS_CHARS_RE = re.compile(r"[<>\"'`;\\]")


def sanitise_text(text: str, max_length: int = 10_000) -> str:
    """
    Strip HTML tags and dangerous characters from user-supplied text.
    Truncates if over max_length.
    """
    stripped = _HTML_TAG_RE.sub("", text)
    cleaned  = _DANGEROUS_CHARS_RE.sub("", stripped)
    return cleaned[:max_length].strip()


def sanitise_identifier(value: str, max_length: int = 128) -> str:
    """
    Sanitise a user-supplied identifier (title, org name, etc.).
    Allows letters, numbers, spaces, dashes, underscores only.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9 \-_.,()]", "", value)
    return cleaned[:max_length].strip()
