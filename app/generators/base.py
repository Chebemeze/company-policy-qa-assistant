"""The generator interface.

This is the only place a provider may differ. ``GenerationResult`` is the stable
contract between the pipeline and any backend, so nothing downstream can tell
which provider produced an answer.

Example:
    >>> class Echo:
    ...     name = "echo"
    ...     def generate(self, question, chunks):
    ...         return GenerationResult(True, "answer", [chunks[0].chunk_id])
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..chunker import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved policy section, in the form a generator sees it.

    Attributes:
        chunk_id: Identifier the generator may cite.
        doc_id: Source document name without the extension.
        section: Section number as a string.
        text: Section body.
        score: Retrieval score, rounded for stable logging.
    """

    chunk_id: str
    doc_id: str
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class GenerationResult:
    """What a generator returns. Provider-independent.

    Attributes:
        answered: Whether the generator found the answer in the supplied chunks.
        answer: Prose answer, or an empty string when not answered.
        used_chunk_ids: Ids of the chunks the answer relies on. Every id must
            appear in the chunks the generator was given.
    """

    answered: bool
    answer: str
    used_chunk_ids: list[str]


class GeneratorError(RuntimeError):
    """A provider failure. The API layer maps this to HTTP 500."""


class Generator(Protocol):
    """Structural type every provider adapter satisfies.

    Attributes:
        name: Short provider name, used in logs and the startup banner.
    """

    name: str

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """Answer a question using only the supplied chunks.

        Args:
            question: User question.
            chunks: Retrieved policy sections the answer may cite.

        Returns:
            A :class:`GenerationResult`.

        Raises:
            GeneratorError: If the provider fails or rejects credentials.
        """
        ...


def as_retrieved(chunks: list[tuple[Chunk, float]]) -> list[RetrievedChunk]:
    """Convert scored chunks into the generator-facing type.

    Args:
        chunks: ``(chunk, score)`` pairs from the retriever.

    Returns:
        The same chunks as :class:`RetrievedChunk` objects, scores rounded to
        four decimal places.
    """
    return [
        RetrievedChunk(c.chunk_id, c.doc_id, str(c.section), c.text, round(score, 4))
        for c, score in chunks
    ]
