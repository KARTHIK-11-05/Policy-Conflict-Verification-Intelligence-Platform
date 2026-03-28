"""
Pluggable clause segmentation engine.

Two strategies are provided:
  1. RuleBasedSegmenter   — regex + heuristic boundary detection (fast, deterministic)
  2. SemanticSegmenter    — sentence-window cosine similarity split (quality, slower)

Both implement the base ClauseSegmenter interface so they can be swapped via config.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.core.logging import get_logger

logger = get_logger(__name__)


# ── Data contract ─────────────────────────────────────────────────────────────

@dataclass
class RawClause:
    order_index: int
    text: str
    segmentation_method: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)


# ── Abstract base ─────────────────────────────────────────────────────────────

class ClauseSegmenter(ABC):
    """All segmenters must implement this interface."""

    name: str = "base"

    @abstractmethod
    def segment(self, text: str) -> list[RawClause]:
        ...


# ── Strategy 1: Rule-based ────────────────────────────────────────────────────

# Common legal clause openers
_CLAUSE_STARTERS = re.compile(
    r"(?m)^(?:"
    r"\d+[\.\)]\s+"           # "1. " or "1) "
    r"|\([a-zA-Z\d]+\)\s+"   # "(a) " or "(i) "
    r"|Article\s+\d+"
    r"|Section\s+\d+"
    r"|Clause\s+\d+"
    r"|PART\s+[IVX\d]+"
    r"|Schedule\s+\d+"
    r")",
    re.IGNORECASE,
)

_MIN_CLAUSE_CHARS = 40   # discard noise fragments


def _split_by_double_newline(text: str) -> list[str]:
    """Paragraph-level split as a baseline."""
    return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]


class RuleBasedSegmenter(ClauseSegmenter):
    """
    Deterministic segmenter using numbered lists, paragraph gaps,
    and well-known legal clause headers.
    """

    name = "rule_based"

    def segment(self, text: str) -> list[RawClause]:
        # Step 1: try numbered / labelled split
        positions = [m.start() for m in _CLAUSE_STARTERS.finditer(text)]

        if len(positions) >= 3:
            chunks = self._split_at_positions(text, positions)
        else:
            # Fallback: paragraph split
            chunks = _split_by_double_newline(text)

        clauses: list[RawClause] = []
        for idx, chunk in enumerate(chunks):
            chunk = chunk.strip()
            if len(chunk) < _MIN_CLAUSE_CHARS:
                continue
            clauses.append(
                RawClause(
                    order_index=len(clauses),
                    text=chunk,
                    segmentation_method=self.name,
                )
            )

        logger.info("rule_based_segmentation", total_clauses=len(clauses))
        return clauses

    @staticmethod
    def _split_at_positions(text: str, positions: list[int]) -> list[str]:
        chunks = []
        for i, pos in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else len(text)
            chunks.append(text[pos:end])
        return chunks


# ── Strategy 2: Semantic similarity-based ─────────────────────────────────────

_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_MIN_SENTENCES_PER_CLAUSE = 2
_SIMILARITY_THRESHOLD = 0.75   # cosine sim — drop boundary if sentences are similar


class SemanticSegmenter(ClauseSegmenter):
    """
    Semantic segmenter using sentence embeddings.

    Algorithm:
      1. Split text into sentences.
      2. Compute cosine similarity between consecutive sentence windows.
      3. Insert a clause boundary where similarity drops below threshold.
    """

    name = "semantic"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model_name = model_name
        self._model = None  # lazy-loaded

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
            logger.info("semantic_model_loaded", model=self._model_name)
        return self._model

    def segment(self, text: str) -> list[RawClause]:
        import numpy as np

        sentences = [s.strip() for s in _SENT_BOUNDARY.split(text) if s.strip()]
        if len(sentences) < 4:
            # Too few sentences — return as a single clause
            return [RawClause(0, text.strip(), self.name)]

        model = self._load_model()
        embeddings = model.encode(sentences, batch_size=32, show_progress_bar=False)

        # Normalise
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-9)

        # Cosine similarity between consecutive sentences
        sims = np.einsum("ij,ij->i", embeddings[:-1], embeddings[1:])

        # Find boundary positions (low similarity = topic shift)
        boundaries: list[int] = [0]
        window: list[str] = []
        for i, sim in enumerate(sims):
            window.append(sentences[i])
            if sim < _SIMILARITY_THRESHOLD and len(window) >= _MIN_SENTENCES_PER_CLAUSE:
                boundaries.append(i + 1)
                window = []
        boundaries.append(len(sentences))

        clauses: list[RawClause] = []
        for b_idx in range(len(boundaries) - 1):
            chunk = " ".join(sentences[boundaries[b_idx] : boundaries[b_idx + 1]])
            if len(chunk.strip()) < _MIN_CLAUSE_CHARS:
                continue
            clauses.append(RawClause(len(clauses), chunk.strip(), self.name))

        logger.info("semantic_segmentation", total_clauses=len(clauses))
        return clauses


# ── Factory ───────────────────────────────────────────────────────────────────

def get_segmenter(method: str = "rule_based") -> ClauseSegmenter:
    """Return a segmenter instance by name (pluggable for experiments)."""
    registry: dict[str, type[ClauseSegmenter]] = {
        "rule_based": RuleBasedSegmenter,
        "semantic": SemanticSegmenter,
    }
    if method not in registry:
        raise ValueError(f"Unknown segmentation method: {method!r}. Choose from {list(registry)}")
    return registry[method]()
