"""
Extractive summariser — no LLM required.

Algorithm:
  1. Sentence tokenise the raw_text
  2. TF-IDF score each sentence
  3. Select top-N highest scoring sentences for the overview
  4. Assign pros/cons heuristically based on keyword lists
  5. Identify key clauses by clause order + score
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from app.core.logging import get_logger

logger = get_logger(__name__)

_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

_PRO_KEYWORDS = {
    "provide", "ensure", "protect", "support", "allow", "benefit",
    "right", "guarantee", "compensation", "access", "entitle",
}
_CON_KEYWORDS = {
    "liable", "liability", "penalty", "restrict", "prohibit", "waive",
    "terminate", "forfeit", "obligation", "banned", "excluded", "fine",
    "breach", "damages", "indemnify",
}


@dataclass
class ExtractiveResult:
    overview: str
    pros: list[str]
    cons: list[str]
    key_clauses: list[dict]


def _tokenise_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if len(s.strip()) > 20]


def _tf_idf_scores(sentences: list[str]) -> list[float]:
    """Simple unigram TF-IDF approximation per sentence."""
    # Global DF
    all_words = []
    doc_words = []
    for sent in sentences:
        words = re.findall(r"\b[a-z]{3,}\b", sent.lower())
        doc_words.append(Counter(words))
        all_words.extend(set(words))

    df = Counter(all_words)
    n = len(sentences)

    import math
    scores = []
    for dw in doc_words:
        score = 0.0
        total_terms = sum(dw.values()) or 1
        for word, freq in dw.items():
            tf = freq / total_terms
            idf = math.log((n + 1) / (df[word] + 1))
            score += tf * idf
        scores.append(score)
    return scores


def _classify_pro_con(sentence: str) -> str | None:
    """Return 'pro', 'con', or None based on keyword matching."""
    words = set(re.findall(r"\b[a-z]+\b", sentence.lower()))
    if words & _CON_KEYWORDS:
        return "con"
    if words & _PRO_KEYWORDS:
        return "pro"
    return None


def extractive_summarise(
    raw_text: str,
    clauses: list = None,
    n_overview_sentences: int = 5,
    n_key_clauses: int = 5,
) -> ExtractiveResult:
    """
    Build a structured summary without an LLM.

    Args:
        raw_text:             Full policy text
        clauses:              Optional list of Clause ORM objects
        n_overview_sentences: Number of top sentences for the overview
        n_key_clauses:        Number of key clauses to highlight
    """
    sentences = _tokenise_sentences(raw_text)
    if not sentences:
        return ExtractiveResult(
            overview=raw_text[:500],
            pros=[],
            cons=[],
            key_clauses=[],
        )

    scores = _tf_idf_scores(sentences)

    # Overview: top-N sentences by score, in original order
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_indices = sorted(ranked_indices[:n_overview_sentences])
    overview = " ".join(sentences[i] for i in top_indices)

    # Pros / Cons
    pros: list[str] = []
    cons: list[str] = []
    for sent in sentences:
        kind = _classify_pro_con(sent)
        if kind == "pro" and len(pros) < 5:
            pros.append(sent)
        elif kind == "con" and len(cons) < 5:
            cons.append(sent)

    # Key clauses from clause list (if provided)
    key_clauses: list[dict] = []
    if clauses:
        clause_scores = []
        for clause in clauses:
            clause_sents = _tokenise_sentences(clause.text)
            if not clause_sents:
                continue
            clause_sent_scores = _tf_idf_scores(clause_sents)
            avg_score = sum(clause_sent_scores) / len(clause_sent_scores) if clause_sent_scores else 0
            clause_scores.append((clause, avg_score))

        clause_scores.sort(key=lambda x: x[1], reverse=True)
        for clause, score in clause_scores[:n_key_clauses]:
            key_clauses.append({
                "order_index": clause.order_index,
                "text": clause.text[:300] + ("..." if len(clause.text) > 300 else ""),
                "reason": "High information density (TF-IDF)",
                "score": round(score, 4),
            })

    logger.info(
        "extractive_summary_complete",
        sentences=len(sentences),
        pros=len(pros),
        cons=len(cons),
        key_clauses=len(key_clauses),
    )
    return ExtractiveResult(overview=overview, pros=pros, cons=cons, key_clauses=key_clauses)
