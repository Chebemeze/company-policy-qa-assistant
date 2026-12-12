"""The request pipeline, from question to validated answer.

Order is enforced here and matters:

    embed → retrieve → gate (refuse, never call the generator)
          → generate → validate chunk ids → slice quotes → check invariants

Everything except ``generator.generate(...)`` is provider-independent.

Example:
    >>> pipe = Pipeline(Index.build(Encoder()), Encoder(), build_generator())
    >>> answer = pipe.ask("How much paternity leave do I get?")
    >>> answer.answered
    True
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from . import config
from .citations import build_citations
from .generators import Generator, as_retrieved
from .index import Encoder, Index
from .retriever import GateDecision, Retriever

log = logging.getLogger(__name__)


class ResponseInvariantError(RuntimeError):
    """A response that would violate the API contract. Surfaced as HTTP 500."""


@dataclass
class Answer:
    """A finished answer and the evidence behind it.

    Attributes:
        question: The question as it was asked, echoed back unchanged.
        answered: Whether the corpus answered the question.
        answer: Prose answer, or the fixed refusal sentence when not answered.
        citations: Contract-shaped citation dicts; empty when not answered.
        gate: The refusal decision that let this question through.
        top_score: Cosine of the best-matching chunk.
    """

    question: str
    answered: bool
    answer: str
    citations: list[dict]
    gate: GateDecision | None = None
    top_score: float = 0.0


class Pipeline:
    """Runs one question through retrieval, generation and validation.

    Attributes:
        index: The policy index.
        encoder: Encoder used for retrieval.
        generator: Answer generator.
        retriever: Retriever and refusal gate.
    """

    def __init__(self, index: Index, encoder: Encoder, generator: Generator) -> None:
        """Wire a pipeline to its retrieval and generation dependencies.

        Args:
            index: Policy index to search.
            encoder: Encoder used for retrieval.
            generator: Answer generator.
        """
        self.index = index
        self.encoder = encoder
        self.generator = generator
        self.retriever = Retriever(index, encoder)

    def ask(self, question: str) -> Answer:
        """Answer a question from the policy corpus.

        Args:
            question: User question, already validated as non-empty.

        Returns:
            An :class:`Answer`. Refusals carry the fixed refusal sentence and no
            citations.

        Raises:
            ResponseInvariantError: If the generator cites a chunk it was not
                shown, answers with empty text, or otherwise produces a response
                the contract forbids.
            GeneratorError: If the provider fails in a way that is not retryable.
        """
        hits = self.retriever.retrieve(question)
        decision = self.retriever.gate(question, hits)

        if decision.refuse:
            log.info(
                "[ask] gate=refuse cos=%.3f cov=%.2f missing=%s",
                decision.max_cosine,
                decision.coverage,
                ",".join(decision.missing_terms) or "-",
            )
            return Answer(question, False, config.REFUSAL_TEXT, [], decision, decision.max_cosine)

        # The gate, the generator and the citation check share one window, so a
        # citation can only ever name a chunk the model was actually shown.
        cited_scope = {c.chunk_id: c for c, _ in hits}

        result = self.generator.generate(question, as_retrieved(hits))

        if not result.answered:
            log.info("[ask] generator=refuse (%s)", self.generator.name)
            return Answer(question, False, config.REFUSAL_TEXT, [], decision, decision.max_cosine)

        unknown = [i for i in result.used_chunk_ids if i not in cited_scope]
        if unknown:
            raise ResponseInvariantError(f"generator returned unknown chunk ids: {unknown}")

        used = [cited_scope[i] for i in result.used_chunk_ids] or [c for c, _ in hits[:1]]
        citations = build_citations(used)

        answer_text = result.answer.strip()
        if not answer_text:
            raise ResponseInvariantError("generator answered with empty text")

        ans = Answer(question, True, answer_text, citations, decision, decision.max_cosine)
        validate(ans)
        log.info(
            "[ask] gate=answer cos=%.3f cov=%.2f gen=%s cites=%d",
            decision.max_cosine,
            decision.coverage,
            self.generator.name,
            len(citations),
        )
        return ans


def validate(ans: Answer) -> None:
    """Check the response invariants the API contract requires.

    Args:
        ans: Answer about to be returned to the client.

    Returns:
        None.

    Raises:
        ResponseInvariantError: If an answered response has no citations, a
            citation is missing a field or has a non-string section, or a
            refusal carries citations.
    """
    if ans.answered:
        if not ans.citations:
            raise ResponseInvariantError("answered=true but no citations")
        for c in ans.citations:
            if not c.get("doc_id") or not str(c.get("section")) or not c.get("quote"):
                raise ResponseInvariantError("citation missing a required field")
            if not isinstance(c["section"], str):
                raise ResponseInvariantError("citation section must be a string")
    else:
        if ans.citations:
            raise ResponseInvariantError("answered=false but citations present")
