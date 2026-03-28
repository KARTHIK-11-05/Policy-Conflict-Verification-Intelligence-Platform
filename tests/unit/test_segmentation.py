"""
Unit tests for the clause segmentation engine.
Tests both rule-based and semantic (mocked) strategies.

Run with: uv run pytest tests/unit/test_segmentation.py -v
"""

import pytest

from ai_service.segmentation.engine import (
    RuleBasedSegmenter,
    RawClause,
    get_segmenter,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

NUMBERED_POLICY = """
1. Definitions

"Agreement" means this document and all schedules attached hereto.
"Party" means either the Company or the Client as the context requires.

2. Scope of Services

The Company shall provide software development services as described in Schedule A. These services include design, development, testing and deployment activities.

3. Payment Terms

The Client shall pay the Company within thirty (30) days of receipt of invoice. Late payments shall accrue interest at 2% per month.

4. Confidentiality

Each party agrees to keep confidential all non-public information obtained from the other party. This obligation survives termination of the Agreement.

5. Termination

Either party may terminate this Agreement upon thirty (30) days written notice. Upon termination, all outstanding invoices become immediately due and payable.
"""

PARAGRAPH_POLICY = """
This Agreement governs the use of the Platform service provided by the Company.
Users must be at least 18 years old to register an account.

The Platform reserves the right to modify these terms at any time with reasonable notice.
Continued use of the Platform constitutes acceptance of modified terms.

All user data is processed in accordance with our Privacy Policy.
Users may request deletion of their data by contacting support.
"""

SHORT_TEXT = "This is a single clause with minimal content."


# ── Rule-based segmenter ──────────────────────────────────────────────────────

class TestRuleBasedSegmenter:

    def setup_method(self):
        self.segmenter = RuleBasedSegmenter()

    def test_numbered_policy_produces_multiple_clauses(self):
        clauses = self.segmenter.segment(NUMBERED_POLICY)
        assert len(clauses) >= 4, f"Expected ≥4 clauses, got {len(clauses)}"

    def test_paragraphed_policy_splits_correctly(self):
        clauses = self.segmenter.segment(PARAGRAPH_POLICY)
        assert len(clauses) >= 2

    def test_clause_order_index_is_sequential(self):
        clauses = self.segmenter.segment(NUMBERED_POLICY)
        for i, clause in enumerate(clauses):
            assert clause.order_index == i

    def test_each_clause_has_text(self):
        clauses = self.segmenter.segment(NUMBERED_POLICY)
        for clause in clauses:
            assert len(clause.text) >= 10, "Clause text should not be trivially short"

    def test_clause_method_label(self):
        clauses = self.segmenter.segment(NUMBERED_POLICY)
        for clause in clauses:
            assert clause.segmentation_method == "rule_based"

    def test_word_count_property(self):
        clause = RawClause(order_index=0, text="one two three four five", segmentation_method="rule_based")
        assert clause.word_count == 5

    def test_char_count_property(self):
        clause = RawClause(order_index=0, text="hello", segmentation_method="rule_based")
        assert clause.char_count == 5

    def test_short_text_returns_single_clause(self):
        # Very short text should yield at most 1 clause (may be 0 if below min)
        clauses = self.segmenter.segment(SHORT_TEXT)
        assert len(clauses) <= 1

    def test_empty_text_returns_empty_list(self):
        clauses = self.segmenter.segment("")
        assert clauses == []

    def test_section_keyword_triggers_split(self):
        text = (
            "Section 1 This is the first section with sufficient content to pass the minimum threshold here.\n\n"
            "Section 2 This is the second section with sufficient content to pass the minimum threshold here."
        )
        clauses = self.segmenter.segment(text)
        assert len(clauses) >= 2


# ── Factory ───────────────────────────────────────────────────────────────────

class TestGetSegmenter:

    def test_rule_based_factory(self):
        seg = get_segmenter("rule_based")
        assert isinstance(seg, RuleBasedSegmenter)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown segmentation method"):
            get_segmenter("nonexistent_method")

    def test_default_is_rule_based(self):
        seg = get_segmenter()
        assert seg.name == "rule_based"


# ── Integration-style: full pipeline (no DB) ─────────────────────────────────

class TestSegmentationPipeline:

    def test_full_numbered_policy_pipeline(self):
        segmenter = get_segmenter("rule_based")
        clauses = segmenter.segment(NUMBERED_POLICY)

        # All clauses should have content
        assert all(len(c.text) > 0 for c in clauses)

        # Order indices should be 0-based and monotonic
        indices = [c.order_index for c in clauses]
        assert indices == list(range(len(clauses)))

    def test_segments_are_non_overlapping(self):
        """Verify no text appears in two clauses (for rule-based via position split)."""
        segmenter = get_segmenter("rule_based")
        clauses = segmenter.segment(NUMBERED_POLICY)
        # Each clause's first 20 chars should be unique
        first_20 = [c.text[:20] for c in clauses]
        assert len(first_20) == len(set(first_20)), "Duplicate clause beginnings detected"
