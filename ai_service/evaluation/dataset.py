"""
Labeled dataset for evaluation.

Format:
  CSV with columns: clause_text_a, clause_text_b, label
  label ∈ {duplicate, modified, new}

This module provides:
  1. A synthetic dataset generator (for dev/testing with no real data)
  2. A CSV loader for real labeled datasets
  3. DatasetItem dataclass
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Label = Literal["duplicate", "modified", "new"]


@dataclass
class DatasetItem:
    clause_a: str
    clause_b: str
    label: Label
    item_id: int = 0


def load_csv_dataset(path: str) -> list[DatasetItem]:
    """
    Load a labeled clause-pair dataset from a CSV file.
    Expected columns: clause_text_a, clause_text_b, label
    """
    items: list[DatasetItem] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            items.append(DatasetItem(
                clause_a=row["clause_text_a"].strip(),
                clause_b=row["clause_text_b"].strip(),
                label=row["label"].strip().lower(),  # type: ignore[arg-type]
                item_id=i,
            ))
    return items


def generate_synthetic_dataset(
    n_duplicate: int = 40,
    n_modified: int = 40,
    n_new: int = 40,
    seed: int = 42,
) -> list[DatasetItem]:
    """
    Generate a synthetic labeled dataset for quick evaluation.

    Duplicate pairs:  identical or near-identical clauses
    Modified pairs:   same topic, different wording (some words swapped)
    New pairs:        unrelated clauses from different topics
    """
    rng = random.Random(seed)

    CLAUSE_POOL = {
        "payment": [
            "The Client shall pay all invoices within thirty (30) days of receipt.",
            "Payment is due within 30 days of invoice date.",
            "All fees must be settled within thirty days of billing.",
            "The client agrees to remit payment within one month of receiving an invoice.",
            "Outstanding balances are payable thirty days from the invoice date.",
        ],
        "confidentiality": [
            "Each party shall keep the other's confidential information strictly private.",
            "Both parties agree to maintain the confidentiality of all shared information.",
            "Confidential data shall not be disclosed to any third party without written consent.",
            "The receiving party must not share proprietary information with external parties.",
            "All non-public information exchanged shall remain confidential for five years.",
        ],
        "termination": [
            "Either party may terminate this agreement with thirty days written notice.",
            "This contract may be ended by either party upon thirty days prior notice.",
            "Termination requires written notification at least 30 days in advance.",
            "Any party may cancel this agreement by providing a month's notice in writing.",
            "The agreement may be dissolved with appropriate advance written notification.",
        ],
        "liability": [
            "Neither party shall be liable for indirect or consequential damages.",
            "Liability is limited to the total fees paid in the preceding twelve months.",
            "No party bears responsibility for incidental or punitive damages.",
            "Maximum liability is capped at the contract value for the prior year.",
            "Consequential losses are excluded from compensation under this agreement.",
        ],
        "ip": [
            "All intellectual property created under this agreement belongs to the client.",
            "Ownership of all work product vests immediately in the commissioning party.",
            "The service provider assigns all IP rights to the client upon payment.",
            "Created materials and inventions are the exclusive property of the purchaser.",
            "IP generated during the engagement is transferred to and owned by the client.",
        ],
    }

    # Synonym substitution table for realistic word swaps
    SYNONYMS: dict[str, list[str]] = {
        "pay": ["remit", "settle", "submit"],
        "payment": ["remittance", "settlement", "fee"],
        "days": ["business days", "calendar days", "working days"],
        "thirty": ["30", "thirty (30)", "14", "60"],
        "client": ["customer", "purchaser", "buyer"],
        "party": ["entity", "side", "counterparty"],
        "agree": ["commit", "undertake", "consent"],
        "confidential": ["proprietary", "non-public", "sensitive"],
        "terminate": ["cancel", "end", "dissolve"],
        "notice": ["notification", "written notice", "advance notice"],
        "liable": ["responsible", "accountable", "culpable"],
        "damages": ["losses", "compensation", "claims"],
        "property": ["ownership", "rights", "assets"],
        "created": ["produced", "developed", "generated"],
        "written": ["documented", "formal", "recorded"],
    }

    def _mutate(clause: str, n_swaps: int = 1) -> str:
        """Return clause with n_swaps word-level synonym substitutions."""
        words = clause.split()
        changed = False
        for _ in range(n_swaps * 3):  # extra attempts
            idx = rng.randint(0, len(words) - 1)
            w = words[idx].lower().rstrip('.,;:')
            if w in SYNONYMS:
                replacement = rng.choice(SYNONYMS[w])
                words[idx] = words[idx].replace(w, replacement)
                changed = True
                break
        if not changed:
            # Fallback: insert a filler adjective in the middle
            mid = len(words) // 2
            filler = rng.choice(["applicable", "relevant", "written", "specified"])
            words.insert(mid, filler)
        return " ".join(words)

    items: list[DatasetItem] = []
    topics = list(CLAUSE_POOL.keys())
    item_id = 0

    # ── DUPLICATE pairs ──────────────────────────────────────────────────────
    # B = A with 1-2 synonym word swaps → embeddings very close (>0.85)
    for _ in range(n_duplicate):
        topic = rng.choice(topics)
        a = rng.choice(CLAUSE_POOL[topic])
        n_swaps = rng.choice([1, 1, 2])  # mostly 1-swap
        b = _mutate(a, n_swaps=n_swaps)
        items.append(DatasetItem(a, b, "duplicate", item_id))
        item_id += 1

    # ── MODIFIED pairs ───────────────────────────────────────────────────────
    # A and B are genuinely different clauses from the same topic
    # (same-topic paraphrase, moderate similarity ~0.60-0.80)
    for _ in range(n_modified):
        topic = rng.choice(topics)
        pool = CLAUSE_POOL[topic]
        a, b = rng.sample(pool, 2)
        items.append(DatasetItem(a, b, "modified", item_id))
        item_id += 1

    # ── NEW pairs ────────────────────────────────────────────────────────────
    # A and B from different policy domains (low similarity <0.55)
    for _ in range(n_new):
        t1, t2 = rng.sample(topics, 2)
        a = rng.choice(CLAUSE_POOL[t1])
        b = rng.choice(CLAUSE_POOL[t2])
        items.append(DatasetItem(a, b, "new", item_id))
        item_id += 1

    rng.shuffle(items)
    return items


def save_dataset_csv(items: list[DatasetItem], path: str) -> None:
    """Persist a dataset to CSV for reproducibility."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_id", "clause_text_a", "clause_text_b", "label"])
        writer.writeheader()
        for item in items:
            writer.writerow({
                "item_id": item.item_id,
                "clause_text_a": item.clause_a,
                "clause_text_b": item.clause_b,
                "label": item.label,
            })
