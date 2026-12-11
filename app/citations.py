"""Assembly of contract-shaped citations.

Quotes are sliced out of the source file by character offset. A generator can only
name a chunk id; it never writes the quote. That is what makes the contract's
word-for-word citation check pass by construction rather than by prompt tuning.

Example:
    >>> citation_for(chunks[0])
    {'doc_id': '01_annual_leave_policy', 'section': '1', 'quote': '...'}
"""

from __future__ import annotations

from pathlib import Path

from . import config
from .chunker import Chunk


def citation_for(chunk: Chunk, policies_dir: Path | None = None) -> dict:
    """Build one citation object for a chunk.

    Args:
        chunk: Chunk that was used in an answer.
        policies_dir: Directory holding the source markdown. Defaults to the
            configured policies directory.

    Returns:
        A dict with exactly the keys the API contract requires: ``doc_id``,
        ``section`` and ``quote``. The quote is the raw file slice, so it is
        verbatim by construction.

    Raises:
        FileNotFoundError: If the chunk's source document is missing.
    """
    base = policies_dir or config.POLICIES_DIR
    raw = (base / f"{chunk.doc_id}.md").read_text(encoding="utf-8")
    quote = raw[chunk.char_start : chunk.char_end].strip("\n")
    return {"doc_id": chunk.doc_id, "section": str(chunk.section), "quote": quote}


def build_citations(chunks: list[Chunk], policies_dir: Path | None = None) -> list[dict]:
    """Build citations for several chunks, one per document section.

    Args:
        chunks: Chunks the answer relied on, in the order the generator cited them.
        policies_dir: Directory holding the source markdown. Defaults to the
            configured policies directory.

    Returns:
        Citation dicts deduplicated by ``(doc_id, section)``, preserving the order
        in which each section first appeared.
    """
    seen: set[tuple[str, str]] = set()
    out: list[dict] = []
    for c in chunks:
        key = (c.doc_id, str(c.section))
        if key in seen:
            continue
        seen.add(key)
        out.append(citation_for(c, policies_dir))
    return out
