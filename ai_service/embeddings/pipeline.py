"""
Core embedding pipeline using sentence-transformers.

Features:
- Lazy model loading (loads once, cached in memory)
- Configurable model via EMBEDDING_MODEL env var
- Batch processing with configurable batch size
- Returns normalised float32 vectors
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

settings = get_settings()
logger = get_logger(__name__)

# Module-level singleton to avoid reloading the model on every request
_model: "SentenceTransformer | None" = None


def get_model() -> "SentenceTransformer":
    """Return the cached SentenceTransformer model, loading it once on first call."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("loading_embedding_model", model=settings.EMBEDDING_MODEL)
        start = time.perf_counter()
        _model = SentenceTransformer(settings.EMBEDDING_MODEL)
        elapsed = (time.perf_counter() - start) * 1000
        logger.info("embedding_model_loaded", model=settings.EMBEDDING_MODEL, load_ms=round(elapsed, 1))
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Encode a list of texts into normalised embedding vectors.

    Args:
        texts: List of strings to embed.

    Returns:
        np.ndarray of shape (len(texts), EMBEDDING_DIMENSION), dtype float32.
        Vectors are L2-normalised so dot-product == cosine similarity.
    """
    if not texts:
        return np.empty((0, settings.EMBEDDING_DIMENSION), dtype=np.float32)

    model = get_model()
    start = time.perf_counter()

    vectors = model.encode(
        texts,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        show_progress_bar=False,
        normalize_embeddings=True,   # unit vectors → cosine sim = dot product
        convert_to_numpy=True,
    )

    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "texts_embedded",
        count=len(texts),
        dim=vectors.shape[1],
        latency_ms=round(elapsed_ms, 2),
        ms_per_text=round(elapsed_ms / max(len(texts), 1), 2),
    )
    return vectors.astype(np.float32)


def embed_single(text: str) -> np.ndarray:
    """Convenience wrapper to embed a single text string."""
    return embed_texts([text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2-normalised vectors (= dot product)."""
    return float(np.dot(a, b))


def pairwise_cosine_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute full N×N cosine similarity matrix for a set of embeddings.
    Assumes vectors are already L2-normalised.
    """
    return (embeddings @ embeddings.T).astype(np.float32)
