"""Index construction and similarity scoring.

Dense embeddings are the primary retriever. BM25 is kept only as an offline
fallback for the case where the embedding model cannot be loaded, and is never
used to re-rank dense results.

Example:
    >>> index = Index.build(Encoder())
    >>> [(c.section, round(s, 3)) for c, s in index.top_k("paternity leave", 2, Encoder())]
    [('2', 0.729), ('3', 0.556)]
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

from . import config
from .chunker import Chunk, chunk_corpus, embed_text

log = logging.getLogger(__name__)


class Encoder:
    """Thin wrapper over fastembed with a lazily created model.

    Vectors are L2-normalised so a dot product equals cosine similarity.

    Attributes:
        available: Whether the dense backend can be used.
    """

    def __init__(self) -> None:
        """Create the wrapper without loading the model yet."""
        self._model = None
        self.available = True

    def _load(self):
        """Load the embedding model on first use.

        Returns:
            The underlying fastembed ``TextEmbedding`` model.
        """
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=config.EMBEDDING_MODEL)
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of chunk texts.

        Args:
            texts: Strings to embed.

        Returns:
            A ``(len(texts), 384)`` float32 matrix of unit-length rows.
        """
        model = self._load()
        vecs = np.array(list(model.embed(texts)), dtype=np.float32)
        return _l2(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single question.

        Args:
            text: Question to embed.

        Returns:
            A unit-length float32 vector of length 384.
        """
        model = self._load()
        v = np.array(next(iter(model.query_embed([text]))), dtype=np.float32)
        return _l2(v.reshape(1, -1))[0]


def _l2(m: np.ndarray) -> np.ndarray:
    """Scale rows to unit length, leaving all-zero rows untouched.

    Args:
        m: Matrix or vector.

    Returns:
        The same shape, normalised along the last axis.
    """
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


def _corpus_hash(policies_dir: Path) -> str:
    """Fingerprint the corpus and the embedding model together.

    Args:
        policies_dir: Directory of markdown policy files.

    Returns:
        A short hex digest that changes whenever a policy or the model changes.
    """
    h = hashlib.sha256()
    for p in sorted(policies_dir.glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    h.update(config.EMBEDDING_MODEL.encode())
    return h.hexdigest()[:16]


class Index:
    """In-memory chunk matrix. No external vector database.

    Attributes:
        chunks: Chunks in matrix row order.
        matrix: ``(len(chunks), 384)`` embedding matrix, empty for the BM25 backend.
        backend: Either ``"dense"`` or ``"bm25"``.
    """

    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, backend: str) -> None:
        """Wrap an already-computed matrix.

        Args:
            chunks: Chunks in matrix row order.
            matrix: Embedding matrix, or an empty array for the BM25 backend.
            backend: Either ``"dense"`` or ``"bm25"``.
        """
        self.chunks = chunks
        self.matrix = matrix
        self.backend = backend
        self._bm25 = None

    @classmethod
    def build(cls, encoder: Encoder | None = None) -> Index:
        """Build an index from the configured policies directory.

        Reuses ``data/vectors.npz`` when its fingerprint matches the corpus and
        model, so a warm start does not re-embed anything.

        Args:
            encoder: Encoder to use for dense retrieval. When ``None``, or when
                embedding fails, the index falls back to BM25 and the service
                still starts.

        Returns:
            An index on the dense backend when embedding succeeded, otherwise on
            the BM25 backend.
        """
        chunks = chunk_corpus(config.POLICIES_DIR)
        digest = _corpus_hash(config.POLICIES_DIR)
        cache = config.VECTOR_CACHE

        if encoder is not None:
            try:
                if cache.exists():
                    blob = np.load(cache, allow_pickle=False)
                    if str(blob.get("digest", "")) == digest and blob["matrix"].shape == (
                        len(chunks),
                        config.EMBEDDING_DIM,
                    ):
                        log.info("[startup] vector cache hit (%s)", cache.name)
                        return cls(chunks, blob["matrix"].astype(np.float32), "dense")
                log.info(
                    "[startup] embedding %d chunks (first run may download ~91 MB)", len(chunks)
                )
                matrix = encoder.embed_documents([embed_text(c) for c in chunks])
                config.DATA_DIR.mkdir(parents=True, exist_ok=True)
                np.savez(cache, matrix=matrix, digest=np.array(digest))
                log.info("[startup] vector cache written (%s)", cache.name)
                return cls(chunks, matrix, "dense")
            except Exception as exc:
                log.warning(
                    "[startup] embedding backend unavailable (%s) — falling back to BM25", exc
                )

        log.warning("[startup] using BM25 fallback retrieval")
        return cls(chunks, np.zeros((len(chunks), 0), dtype=np.float32), "bm25")

    def _bm25_index(self):
        """Build the BM25 index on first use.

        Returns:
            A ``BM25Okapi`` instance over the tokenised chunk texts.
        """
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([_tok(c.text) for c in self.chunks])
        return self._bm25

    def scores(self, question: str, encoder: Encoder) -> np.ndarray:
        """Score every chunk against a question.

        Args:
            question: User question.
            encoder: Encoder used for the dense backend.

        Returns:
            One score per chunk, in ``self.chunks`` order. Dense scores are
            cosines in ``[-1, 1]``. BM25 scores are divided by their maximum so
            they land in a range the refusal thresholds can be compared against.
        """
        if self.backend == "dense":
            q = encoder.embed_query(question)
            return self.matrix @ q

        raw = np.array(self._bm25_index().get_scores(_tok(question)), dtype=np.float32)
        top = float(raw.max()) if raw.size else 0.0
        return raw / top if top > 0 else raw

    def top_k(self, question: str, k: int, encoder: Encoder) -> list[tuple[Chunk, float]]:
        """Return the highest-scoring chunks for a question.

        Args:
            question: User question.
            k: Number of chunks to return.
            encoder: Encoder used for the dense backend.

        Returns:
            ``(chunk, score)`` pairs in descending score order, at most ``k`` of
            them.
        """
        s = self.scores(question, encoder)
        order = np.argsort(-s)[:k]
        return [(self.chunks[i], float(s[i])) for i in order]


def _tok(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens.

    Args:
        text: Text to tokenise.

    Returns:
        The token list used by the BM25 fallback.
    """
    import re

    return re.findall(r"[a-z0-9]+", text.lower())
