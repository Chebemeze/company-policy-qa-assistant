"""Generator registry.

Gemini is the only provider. Adding another one means one new module plus one
line in ``ADAPTERS``; nothing else in the pipeline changes.
"""

from __future__ import annotations

import logging

from .base import GenerationResult, Generator, GeneratorError, RetrievedChunk, as_retrieved
from .gemini import GeminiGenerator

log = logging.getLogger(__name__)

ADAPTERS = {"gemini": GeminiGenerator}


def build_generator() -> Generator:
    """Create the configured generator.

    Returns:
        A ready :class:`Generator`. There is no fallback provider: an un-keyed
        service that can never answer is worse than a clear startup failure.

    Raises:
        GeneratorError: If ``GEMINI_API_KEY`` is not set.
    """
    from .. import config

    if not config.settings.gemini_api_key:
        raise GeneratorError(
            "GEMINI_API_KEY is not set. The service generates answers with Gemini "
            "only, so a key is required. Copy .env.example to .env and set it."
        )

    log.info("[config] GENERATOR=gemini → %s", config.settings.gemini_model)
    return GeminiGenerator()


__all__ = [
    "GenerationResult",
    "Generator",
    "GeneratorError",
    "RetrievedChunk",
    "as_retrieved",
    "build_generator",
]
