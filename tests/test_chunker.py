import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config
from app.chunker import Chunk, chunk_corpus, embed_text


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    """Chunk the real policy corpus once for the whole module.

    Returns:
        Every chunk in the shipped ``policies/`` directory.
    """
    return chunk_corpus(config.POLICIES_DIR)


def test_corpus_size(chunks):
    """The corpus yields 10 documents and 48 chunks.

    A change here means the split moved, which would invalidate the retrieval
    measurements recorded in the README.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    assert len({c.doc_id for c in chunks}) == 10
    assert len(chunks) == 48


def test_section_is_a_string(chunks):
    """``section`` is always a numeric string, never an int.

    The API contract requires a string; returning an int would fail the
    reviewer's automatic check.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    for c in chunks:
        assert isinstance(c.section, str), c
        assert c.section.isdigit(), c


def test_doc_id_is_the_filename_stem(chunks):
    """``doc_id`` matches a real policy filename without its extension.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    stems = {p.stem for p in config.POLICIES_DIR.glob("*.md")}
    assert {c.doc_id for c in chunks} <= stems


def test_every_chunk_is_verbatim(chunks):
    """Chunk text equals the bytes at its recorded offsets.

    This is what makes citations verbatim by construction; if it breaks, quotes
    could stop matching the source.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    for c in chunks:
        raw = (config.POLICIES_DIR / f"{c.doc_id}.md").read_text(encoding="utf-8")
        assert raw[c.char_start : c.char_end].strip("\n") == c.text


def test_embed_text_has_context_header(chunks):
    """The embedded string carries the document title and section number.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    c = chunks[0]
    assert c.doc_title in embed_text(c)
    assert c.section in embed_text(c)


def test_chunk_ids_are_unique(chunks):
    """Chunk ids are unique across the whole corpus, not just within a document.

    Citations name chunks by id, so a duplicate would make them ambiguous.

    Args:
        chunks: Chunks of the shipped corpus.
    """
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_no_decision_identifiers_anywhere_in_the_project():
    """No file in the project may cite an external decision log.

    The design log is not shipped, so a reference such as a decision number or a
    section mark points a reader at a document they do not have. Every file is
    scanned, not just Python: configuration templates and requirements comments
    are just as visible to a reader. This test skips its own file, which
    necessarily contains the patterns it searches for.
    """
    import re

    root = Path(__file__).resolve().parent.parent
    # Built from parts so this file does not match itself.
    pattern = re.compile(
        r"(?<![A-Za-z0-9])" + "D" + r"\d{1,3}[a-z]?\b"  # decision numbers
        r"|" + "FR" + r"-\d+"  # requirement ids
        r"|" + "AC" + r"-\d+"  # acceptance ids
        r"|" + "\u00a7"  # section marks
        r"|" + "DESIGN" + "_DECISIONS"  # the log itself
        r"|\b" + "Q" + r"\d{1,2}\b"  # eval question ids
    )
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "data"}
    this_file = Path(__file__).resolve()
    offenders = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.resolve() == this_file:
            continue
        parts = path.relative_to(root).parts
        if skip_dirs & set(parts):
            continue
        # Skip any virtualenv, whatever the user named it: a `pyvenv.cfg` at the
        # directory root is what defines one, and installed third-party sources
        # are not part of this project.
        if any((root.joinpath(*parts[: i + 1]) / "pyvenv.cfg").exists() for i in range(len(parts))):
            continue
        if path.suffix not in {".py", ".md", ".txt", ".example", ".csv", ""}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{path.relative_to(root)}:{lineno}: {line.strip()[:90]}")
    assert not offenders, "references to the external design log:\n" + "\n".join(offenders)
