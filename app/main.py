"""FastAPI application: the HTTP surface described in ``API_CONTRACT.md``.

Two rules are enforced here:

* every response body is JSON of the agreed shape, including errors, where
  FastAPI's default ``{"detail": [...]}`` is explicitly replaced;
* a failure never looks like a refusal — a failed request returns 500, never a
  200 with ``answered: false``.

Example:
    $ uvicorn app.main:app --port 8000
    $ curl -s localhost:8000/health
    {"status":"ok"}
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import config
from .generators import GeneratorError, build_generator
from .index import Encoder, Index
from .pipeline import Pipeline, ResponseInvariantError

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("policy_qa")


class AskRequest(BaseModel):
    """Request body for ``POST /ask``.

    Attributes:
        question: The user's question. Length is bounded by the contract, and an
            empty value is rejected by the endpoint with a 422.
    """

    question: str = Field(..., min_length=1, max_length=config.settings.max_question_len)


_state: dict[str, Pipeline | None] = {"pipeline": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the index and generator before the service accepts traffic.

    Startup blocks until retrieval is ready, so ``/health`` cannot report ok for
    a half-built service. A missing ``GEMINI_API_KEY`` is fatal here: the only
    generator needs it, and a service that boots but can never answer is a worse
    outcome than a startup error that names the missing variable.

    Args:
        app: The FastAPI application.

    Yields:
        Control back to the server for the lifetime of the process.

    Raises:
        RuntimeError: If no generator can be built, e.g. the key is missing.
    """
    encoder = Encoder()
    index = Index.build(encoder)
    try:
        generator = build_generator()
    except GeneratorError as exc:
        log.error("[startup] cannot start: %s", exc)
        raise RuntimeError(str(exc)) from exc
    _state["pipeline"] = Pipeline(index, encoder, generator)
    log.info(
        "[startup] ready — retrieval=%s generator=%s chunks=%d port=%d",
        index.backend,
        generator.name,
        len(index.chunks),
        config.settings.port,
    )
    yield
    _state["pipeline"] = None


app = FastAPI(
    title="Company Policy Q&A Assistant",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url=None,
)


def _pipeline() -> Pipeline:
    """Return the running pipeline.

    Returns:
        The pipeline built during startup.

    Raises:
        ResponseInvariantError: If called before startup finished, which would
            otherwise surface as a confusing attribute error.
    """
    pipe = _state["pipeline"]
    if pipe is None:  # defensive: never leak a half-built service
        raise ResponseInvariantError("service not ready")
    return pipe


@app.get("/health")
def health() -> dict:
    """Report liveness.

    Returns:
        Exactly ``{"status": "ok"}``, as the contract requires.
    """
    return {"status": "ok"}


@app.post("/ask")
def ask(payload: AskRequest) -> JSONResponse:
    """Answer one question from the policy corpus.

    Declared ``def`` rather than ``async def`` so FastAPI runs it in a threadpool;
    embedding is CPU-bound and would otherwise block the event loop.

    Args:
        payload: Validated request body.

    Returns:
        A 200 JSON response with ``question``, ``answered``, ``answer`` and
        ``citations``. The question is echoed exactly as received.

    Raises:
        Exception: Anything unhandled is mapped to a 500 JSON body by the
            exception handlers below.
    """
    question = payload.question
    if not question.strip():
        return JSONResponse(status_code=422, content={"error": "question must not be empty"})

    ans = _pipeline().ask(question)
    return JSONResponse(
        status_code=200,
        content={
            "question": ans.question,
            "answered": ans.answered,
            "answer": ans.answer,
            "citations": ans.citations,
        },
    )


# ── error handlers: the contract's shape, never FastAPI's ─────────────────
def _short_validation_message(exc: RequestValidationError) -> str:
    """Reduce a pydantic validation error to one short contract-shaped message.

    Args:
        exc: The validation error raised by FastAPI.

    Returns:
        A short sentence suitable for ``{"error": ...}``.
    """
    for err in exc.errors():
        loc = err.get("loc") or ()
        field = loc[-1] if loc else ""
        etype = err.get("type", "")
        if field == "question":
            if etype == "missing":
                return "question is required"
            if etype == "string_too_long":
                return f"question must be at most {config.settings.max_question_len} characters"
            if etype in ("string_too_short", "too_short"):
                return "question must not be empty"
            if etype == "string_type":
                return "question must be a string"
        if etype == "json_invalid":
            return "request body must be valid JSON"
    return "invalid request"


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Map request validation failures to a 422 with a short message.

    Args:
        request: The incoming request.
        exc: The validation error.

    Returns:
        A 422 JSON response whose body is ``{"error": "<short message>"}``.
    """
    msg = _short_validation_message(exc)
    log.info("[ask] 422 %s", msg)
    return JSONResponse(status_code=422, content={"error": msg})


@app.exception_handler(ResponseInvariantError)
async def invariant_handler(request: Request, exc: ResponseInvariantError):
    """Map a broken response invariant to a 500.

    Args:
        request: The incoming request.
        exc: The invariant violation.

    Returns:
        A 500 JSON response with a generic message, never a partial answer.
    """
    log.error("[error] response invariant violated: %s", exc)
    return JSONResponse(status_code=500, content={"error": "internal error"})


@app.exception_handler(GeneratorError)
async def generator_handler(request: Request, exc: GeneratorError):
    """Map a provider failure to a 500.

    Args:
        request: The incoming request.
        exc: The provider error.

    Returns:
        A 500 JSON response carrying the provider's short message.
    """
    log.error("[error] %s", exc)
    return JSONResponse(
        status_code=500, content={"error": str(exc) or "model provider unavailable"}
    )


@app.exception_handler(StarletteHTTPException)
async def http_handler(request: Request, exc: StarletteHTTPException):
    """Rewrite framework HTTP errors into the contract's shape.

    Args:
        request: The incoming request.
        exc: The HTTP exception, e.g. a 404 for an unknown path.

    Returns:
        A JSON response with ``{"error": "<detail>"}`` at the same status code.
    """
    detail = exc.detail if isinstance(exc.detail, str) else "request failed"
    return JSONResponse(status_code=exc.status_code, content={"error": detail})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    """Catch anything not handled above so the body is never HTML.

    Args:
        request: The incoming request.
        exc: The unhandled exception.

    Returns:
        A 500 JSON response with a generic message.
    """
    log.exception("[error] unhandled: %s", exc)
    return JSONResponse(status_code=500, content={"error": "internal error"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=config.settings.port)
