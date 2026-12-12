import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config
from app.retriever import content_terms, coverage


@pytest.fixture(scope="module")
def corpus() -> str:
    """Read the whole policy corpus as one lowercased string.

    Returns:
        Concatenated, lowercased contents of every policy document.
    """
    return "\n".join(
        p.read_text(encoding="utf-8").lower() for p in sorted(config.POLICIES_DIR.glob("*.md"))
    )


def test_content_terms_drops_stopwords_and_numbers():
    """Only content-bearing words survive term extraction."""
    terms = content_terms("How much paternity leave do I get after 30 days?")
    assert "paternity" in terms
    assert "leave" in terms
    assert "how" not in terms
    assert "30" not in " ".join(terms)


def test_signals_separate_answerable_from_refusals(corpus):
    """Separation check: every answerable question covers more terms than any refusal."""
    answerable = [
        "How many days of annual leave do I get after my probation ends?",
        "Which days am I expected to be in the office?",
        "How much paternity leave do I get?",
        (
            "I stayed in a hotel costing NGN 70,000 per night on a domestic work trip. "
            "Is that within the limit, and who needs to approve my claim?"
        ),
        (
            "The company paid NGN 300,000 for my certification. If I resign 8 months "
            "after finishing it, what do I owe, and what happens to my unused annual leave?"
        ),
    ]
    unanswerable = [
        "What percentage of my salary does the company contribute to my pension?",
        "Can I bring my dog to the office?",
        "What is the vesting schedule for employee stock options?",
    ]
    lowest_answerable = min(coverage(q, corpus)[0] for q in answerable)
    highest_refuse = max(coverage(q, corpus)[0] for q in unanswerable)
    assert lowest_answerable > highest_refuse, (lowest_answerable, highest_refuse)
    assert lowest_answerable >= 0.75
    assert highest_refuse <= 0.70
    assert lowest_answerable >= 0.50, lowest_answerable


def test_missing_terms_are_reported(corpus):
    """Terms absent from the corpus are returned, not just counted.

    Args:
        corpus: The lowercased corpus.
    """
    cov, missing = coverage("Can I bring my dog to the office?", corpus)
    assert "dog" in missing
    assert cov < 0.70
