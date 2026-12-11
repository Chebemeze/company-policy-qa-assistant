"""Heading-aware chunking of the policy corpus.

One ``## n. Section`` heading becomes one chunk. Chunking is deterministic Python
with no model involved, and every chunk keeps the character span it was cut from
so a citation quote can be sliced out verbatim instead of being written by a model.

Example:
    >>> chunks = chunk_corpus(Path("policies"))
    >>> chunks[0].doc_id
    '01_annual_leave_policy'
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s+(.+?)\s*$", re.MULTILINE)
DOC_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    """A single policy section, plus the offsets needed to quote it verbatim.

    Attributes:
        chunk_id: Identifier the generator may cite, e.g. ``"c04"``.
        doc_id: Source filename without the extension, e.g.
            ``"04_business_travel_policy"``.
        doc_title: Title from the document's ``#`` heading.
        section: Top-level heading number. Always a string, e.g. ``"4"``, because
            the API contract requires ``section`` to be a string.
        section_title: Heading text after the number, e.g. ``"Accommodation"``.
        text: Verbatim body of the section.
        char_start: Offset of the body in the source file.
        char_end: Offset one past the body in the source file.
    """

    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    section_title: str
    text: str
    char_start: int
    char_end: int

    def as_dict(self) -> dict:
        """Return the chunk as a plain dictionary.

        Returns:
            A dict with one key per field.
        """
        return asdict(self)


def chunk_document(path: Path) -> list[Chunk]:
    """Split one markdown policy file into one chunk per ``## n.`` section.

    Args:
        path: Markdown file to split.

    Returns:
        Chunks in document order. A file with no ``##`` headings yields a single
        chunk holding the whole file, with ``section`` set to ``"0"``.
    """
    raw = path.read_text(encoding="utf-8")
    doc_id = path.stem
    m = DOC_TITLE_RE.search(raw)
    doc_title = m.group(1) if m else doc_id

    headings = list(SECTION_RE.finditer(raw))
    if not headings:
        return [Chunk("c00", doc_id, doc_title, "0", "", raw.strip(), 0, len(raw))]

    out: list[Chunk] = []
    for i, h in enumerate(headings):
        start = h.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(raw)
        text = raw[start:end].strip("\n")
        if not text.strip():
            continue
        out.append(
            Chunk(
                chunk_id=f"c{len(out):02d}",
                doc_id=doc_id,
                doc_title=doc_title,
                section=h.group(1),
                section_title=h.group(2),
                text=text,
                char_start=start,
                char_end=end,
            )
        )
    return out


def chunk_corpus(policies_dir: Path) -> list[Chunk]:
    """Chunk every markdown file in a directory and renumber ids globally.

    Args:
        policies_dir: Directory of markdown policy files.

    Returns:
        All chunks, ordered by filename then document order, with unique
        ``chunk_id`` values.

    Raises:
        AssertionError: If any chunk is not an exact substring of its source file.
    """
    chunks: list[Chunk] = []
    for doc in sorted(policies_dir.glob("*.md")):
        chunks.extend(chunk_document(doc))
    # chunk ids are per-document when built; renumber globally so they are unique
    chunks = [
        Chunk(
            f"c{i:02d}",
            c.doc_id,
            c.doc_title,
            c.section,
            c.section_title,
            c.text,
            c.char_start,
            c.char_end,
        )
        for i, c in enumerate(chunks)
    ]
    _verify_verbatim(policies_dir, chunks)
    return chunks


def _verify_verbatim(policies_dir: Path, chunks: list[Chunk]) -> None:
    """Assert that every chunk's text matches its recorded source span.

    Args:
        policies_dir: Directory containing the source files.
        chunks: Chunks to check.

    Raises:
        AssertionError: If a chunk's text differs from the bytes at its offsets.
    """
    for c in chunks:
        raw = (policies_dir / f"{c.doc_id}.md").read_text(encoding="utf-8")
        if raw[c.char_start : c.char_end].strip("\n") != c.text:
            raise AssertionError(f"chunk {c.chunk_id} is not verbatim in {c.doc_id}.md")


def embed_text(c: Chunk) -> str:
    """Build the string that gets embedded for a chunk.

    The document title and section header are prepended to the body so that a
    short section still carries the context of the policy it belongs to.

    Args:
        c: Chunk to render.

    Returns:
        ``"<doc title> > <section>. <section title>"`` followed by the body.
    """
    return f"{c.doc_title} > {c.section}. {c.section_title}\n\n{c.text}"


def corpus_text(policies_dir: Path) -> str:
    """Read the whole corpus as one lowercased string.

    Used by the lexical coverage signal, which asks whether a question's terms
    appear anywhere in the policies.

    Args:
        policies_dir: Directory of markdown policy files.

    Returns:
        Lowercased file contents joined by newlines.
    """
    return "\n".join(
        p.read_text(encoding="utf-8").lower() for p in sorted(policies_dir.glob("*.md"))
    )
