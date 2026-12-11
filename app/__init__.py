"""Company policy question answering service.

A small retrieval-augmented pipeline: the corpus is chunked on section headings,
embedded locally, retrieved with a dense vector search, screened by a refusal gate
and then answered by Gemini using only the retrieved sections. Citations are sliced
from the source files, so quotes are verbatim by construction.

Example:
    >>> from app.index import Encoder, Index
    >>> from app.pipeline import Pipeline
    >>> from app.generators import build_generator
    >>> pipe = Pipeline(Index.build(Encoder()), Encoder(), build_generator())
    >>> pipe.ask("How much paternity leave do I get?").answered
    True
"""
