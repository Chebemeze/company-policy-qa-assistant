"""Retrieval and the two-signal refusal gate.

The gate runs before generation, so refusal is deterministic and does not depend
on any model being reachable.

Example:
    >>> retriever = Retriever(index, encoder)
    >>> decision = retriever.gate("Can I bring my dog to the office?",
    ...                           retriever.retrieve("Can I bring my dog to the office?"))
    >>> decision.refuse
    True
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import config
from .chunker import Chunk, corpus_text
from .index import Encoder, Index

# Words that are part of the question's grammar rather than its subject matter.
# Coverage asks whether the corpus contains the *subject* words of a question, so
# any word that appears in ordinary prose on every topic would make an unanswerable
# question look answerable. Removing them is what lets coverage reach 0.33 for
# "Can I bring my dog to the office?" instead of 0.71.
# Words that are part of the question's grammar rather than its subject matter.
# Coverage asks whether the corpus contains the *subject* words of a question, so
# any word that appears in ordinary prose on any topic would make an unanswerable
# question look answerable. Removing them is what lets coverage fall to 0.33 for
# "Can I bring my dog to the office?" instead of 0.71.
# Kept as a tuple literal (one word per element, several to a line) and converted
# to a set below: the layout stays readable instead of one word per line.
# fmt: off
# Words that are part of the question's grammar rather than its subject matter.
# Coverage asks whether the corpus contains the *subject* words of a question,
# so any word that appears in ordinary prose on any topic would make an
# unanswerable question look answerable. Removing them is what lets coverage
# fall to 0.33 for "Can I bring my dog to the office?" instead of 0.71.
STOPWORDS = frozenset((
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "of", "at",
    "by", "for", "with", "about", "into", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only",
    "own", "same", "so", "than", "too", "very", "can", "will", "just", "should", "now", "i've",
    "we've", "you've", "they've", "i'd", "we'd", "you'd", "they'd", "i'll", "we'll", "you'll",
    "they'll", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't", "doesn't",
    "don't", "didn't", "won't", "wouldn't", "shan't", "shouldn't", "can't", "cannot", "couldn't",
    "mustn't", "let's", "that's", "who's", "what's", "here's", "there's", "when's", "where's",
    "get", "gets", "getting", "got", "much", "many", "need", "needs", "needed", "want", "wants",
))
# fmt: on


@dataclass(frozen=True)
class GateDecision:
    """The refusal decision plus the evidence behind it.

    Attributes:
        refuse: Whether the question should be refused without calling a model.
        max_cosine: Cosine of the best-matching chunk.
        coverage: Fraction of the question's content terms present in the corpus.
        missing_terms: Content terms that appear nowhere in the corpus.
        reason: Human-readable explanation, written to the server log.
    """

    refuse: bool
    max_cosine: float
    coverage: float
    missing_terms: list[str]
    reason: str


def content_terms(question: str) -> list[str]:
    """Extract the content-bearing words from a question.

    Stop-words and numerals are dropped, and duplicates are removed while
    preserving first-seen order.

    Args:
        question: User question.

    Returns:
        Lowercase alphabetic tokens of length two or more that are not stop-words.

    Example:
        >>> content_terms("How much paternity leave do I get?")
        ['paternity', 'leave']
    """
    terms: list[str] = []
    for tok in re.findall(r"[a-zA-Z']+", question.lower()):
        tok = tok.strip("'")
        if not tok or tok in STOPWORDS or len(tok) < 2:
            continue
        if tok not in terms:
            terms.append(tok)
    return terms


def coverage(question: str, corpus: str) -> tuple[float, list[str]]:
    """Measure how much of a question's vocabulary exists anywhere in the corpus.

    Args:
        question: User question.
        corpus: The whole policy corpus as one lowercased string.

    Returns:
        A pair of ``(fraction, missing)``, where ``fraction`` is the share of
        content terms present in the corpus and ``missing`` lists the ones that
        are absent. A question with no content terms returns ``(1.0, [])`` so it
        cannot be refused on this signal alone.
    """
    terms = content_terms(question)
    if not terms:
        return 1.0, []
    missing = [t for t in terms if t not in corpus]
    return (len(terms) - len(missing)) / len(terms), missing


class Retriever:
    """Retrieves chunks and decides whether the corpus can answer at all.

    Attributes:
        index: Index to search.
        encoder: Encoder used for dense scoring.
    """

    def __init__(self, index: Index, encoder: Encoder, policies_dir=None) -> None:
        """Prepare the retriever and read the corpus for the coverage signal.

        Args:
            index: Index to search.
            encoder: Encoder used for dense scoring.
            policies_dir: Directory of markdown policies. Defaults to the
                configured policies directory.
        """
        self.index = index
        self.encoder = encoder
        self._corpus = corpus_text(policies_dir or config.POLICIES_DIR)

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        """Fetch the best-matching chunks for a question.

        Args:
            question: User question.
            k: Number of chunks to return. Defaults to ``settings.top_k``.

        Returns:
            ``(chunk, score)`` pairs in descending score order.
        """
        return self.index.top_k(question, k or config.settings.top_k, self.encoder)

    def gate(self, question: str, hits: list[tuple[Chunk, float]]) -> GateDecision:
        """Decide whether to refuse before any generation happens.

        Refusal requires *both* signals to indicate absence. A weak cosine on its
        own is not enough, because a question can be phrased with synonyms that
        the lexical coverage check cannot see.

        Args:
            question: User question.
            hits: Retrieved chunks, as returned by :meth:`retrieve`.

        Returns:
            The decision, including the measured signals and a short reason.
        """
        max_cos = hits[0][1] if hits else 0.0
        cov, missing = coverage(question, self._corpus)

        low_dense = max_cos < config.settings.tau_dense
        low_cov = cov < config.settings.tau_coverage

        refuse = low_dense and low_cov
        if refuse:
            reason = "no relevant document and the question's subject is absent from the corpus"
        elif low_dense:
            reason = "weak semantic match, but the subject exists in the corpus — answering"
        elif low_cov:
            reason = "some question terms are absent, but a relevant section was found — answering"
        else:
            reason = "relevant section found"
        return GateDecision(refuse, round(max_cos, 4), round(cov, 4), missing, reason)
