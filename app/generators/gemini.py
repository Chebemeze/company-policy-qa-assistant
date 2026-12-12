"""Gemini adapter.

Raw HTTP rather than the vendor SDK: no SDK version churn, one fewer dependency,
and the exact request body stays visible in the repo.

The HTTP client is ``httpx2``; the older ``httpx`` package is deprecated and
Starlette's own test client warns when it falls back to it.

Sampling parameters (``temperature``, ``top_p``, ``top_k``) are deliberately not
sent: on Gemini 3+ they are deprecated and ignored, and Google has said they will
return HTTP 400 in future generations.

Example:
    >>> gen = GeminiGenerator(api_key="...", model="gemini-3.5-flash-lite")
    >>> result = gen.generate("How much paternity leave do I get?", chunks)
    >>> result.used_chunk_ids
    ['c13']
"""

from __future__ import annotations

import json
import logging
import time

import httpx2

from .. import config
from .base import GenerationResult, GeneratorError, RetrievedChunk
from .prompts import SYSTEM_PROMPT, render_user

log = logging.getLogger(__name__)

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "answered": {"type": "boolean"},
        "answer": {"type": "string"},
        "used_chunk_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answered", "answer", "used_chunk_ids"],
}


class GeminiGenerator:
    """Gemini-backed answer generator over raw HTTP.

    Attributes:
        name: Provider name, used in logs and the startup banner.
        api_key: Gemini API key. Falls back to ``settings.gemini_api_key``.
        model: Model id. Falls back to ``settings.gemini_model``.
    """

    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        """Initialise the adapter.

        Args:
            api_key: Gemini API key. Defaults to the configured key.
            model: Model id to call. Defaults to the configured model.
        """
        self.api_key = api_key or config.settings.gemini_api_key
        self.model = model or config.settings.gemini_model
        self._cache: dict[tuple, GenerationResult] = {}

    # -- public ------------------------------------------------------------
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """Answer a question using only the supplied chunks.

        Identical calls are served from an in-process cache when caching is on,
        which keeps repeats stable within one server process.

        Args:
            question: User question.
            chunks: Retrieved policy sections the answer may cite.

        Returns:
            A :class:`GenerationResult`. ``used_chunk_ids`` names only chunks from
            ``chunks``; the pipeline rejects anything else.

        Raises:
            GeneratorError: If the provider fails after the retry budget, rejects
                credentials, or returns an unparseable body.
        """
        key = (question, tuple(c.chunk_id for c in chunks), self.model)
        if config.settings.model_cache and key in self._cache:
            return self._cache[key]

        result = self._call_with_retry(question, chunks)
        if config.settings.model_cache:
            self._cache[key] = result
        return result

    # -- internals ---------------------------------------------------------
    def _call_with_retry(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """Call the provider, retrying once on a retryable failure.

        Args:
            question: User question.
            chunks: Chunks to put in the prompt.

        Returns:
            The provider's parsed result.

        Raises:
            GeneratorError: If both attempts fail.
        """
        last: Exception | None = None
        for attempt in (1, 2):  # hard cap of two attempts
            try:
                return self._call(question, chunks)
            except _Retryable as exc:
                last = exc
                if attempt == 1:
                    time.sleep(_retry_delay(exc))
                    continue
        raise GeneratorError(str(last) if last else "model provider unavailable")

    def _call(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        """Make one HTTP request to the generateContent endpoint.

        Args:
            question: User question.
            chunks: Chunks to put in the prompt.

        Returns:
            The parsed result.

        Raises:
            _Retryable: On 429 or 5xx, so the caller can retry once.
            GeneratorError: On timeout, transport failure, rejected credentials,
                any other status, or an unparseable response body.
        """
        if not self.api_key:
            raise GeneratorError("model provider rejected credentials")

        body = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": render_user(question, chunks)}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
                "maxOutputTokens": 400,
            },
        }

        # One short-lived client per call. The default (extractive) path never
        # reaches this code, so there is nothing to keep warm.
        try:
            with httpx2.Client(timeout=config.settings.request_timeout_s) as client:
                resp = client.post(
                    ENDPOINT.format(model=self.model),
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=body,
                )
        except httpx2.TimeoutException as exc:
            raise GeneratorError("model provider timed out") from exc
        except httpx2.HTTPError as exc:
            raise GeneratorError("model provider unreachable") from exc

        if resp.status_code == 429 or resp.status_code >= 500:
            raise _Retryable(
                f"model provider unavailable (HTTP {resp.status_code})",
                resp.headers.get("Retry-After"),
            )
        if resp.status_code in (401, 403):
            raise GeneratorError("model provider rejected credentials")
        if resp.status_code != 200:
            raise GeneratorError(f"model provider error (HTTP {resp.status_code})")

        payload = resp.json()
        try:
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            data = json.loads(text)
            answered = bool(data["answered"])
            answer = str(data["answer"]).strip()
            ids = [str(i) for i in data.get("used_chunk_ids") or []]
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise GeneratorError("model returned an unparseable response") from exc

        return GenerationResult(answered, answer, ids)


class _Retryable(Exception):
    """A failure worth one more attempt, e.g. rate limiting or a 5xx.

    Attributes:
        retry_after: Value of the provider's ``Retry-After`` header, if any.
    """

    def __init__(self, msg: str, retry_after: str | None = None) -> None:
        """Record the message and the provider's retry hint.

        Args:
            msg: Human-readable failure description.
            retry_after: Raw ``Retry-After`` header value, if the provider sent one.
        """
        super().__init__(msg)
        self.retry_after = retry_after


def _retry_delay(exc: _Retryable) -> float:
    """Choose how long to wait before the retry.

    Args:
        exc: The retryable failure.

    Returns:
        The provider's ``Retry-After`` clamped to 0.5-3.0 seconds, or 1.0 second
        when it is absent or unparseable.
    """
    try:
        return min(max(float(exc.retry_after), 0.5), 3.0) if exc.retry_after else 1.0
    except (TypeError, ValueError):
        return 1.0
