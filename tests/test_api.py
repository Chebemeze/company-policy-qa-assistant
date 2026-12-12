"""Contract tests for the HTTP surface and the response invariants.

Run with: pytest -q

Gemini is the only generator now, so these tests never call the real API. They
build the real index (embedding model is cached after the first run) and replace
the generator with a small stub that mimics the Gemini adapter's contract:
return chunk ids from the retrieved set, or refuse.

What is NOT covered here: whether Gemini's prose is any good. That is what
eval/run_eval.py is for, with a human judging.
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REFUSAL = "The policy documents do not contain information about this."


class StubGenerator:
    """Stands in for GeminiGenerator: same interface, no network, no key.

    Attributes:
        behaviour: One of ``answer``, ``refuse``, ``unknown_id``, ``empty`` or
            ``cite``, selecting how the stub responds.
        chunk_id: Chunk to cite when ``behaviour`` is ``cite``.
        calls: How many times ``generate`` has been called.
    """

    name = "stub"

    def __init__(self, behaviour="answer", chunk_id=None):
        """Configure the stub.

        Args:
            behaviour: Response mode, as described on the class.
            chunk_id: Chunk id to return when ``behaviour`` is ``cite``.
        """
        self.behaviour = behaviour
        self.chunk_id = chunk_id
        self.calls = 0

    def generate(self, question, chunks):
        """Return a canned result in the configured mode.

        Args:
            question: Ignored; the stub does not read the question.
            chunks: Chunks the pipeline retrieved.

        Returns:
            A :class:`GenerationResult` matching the configured behaviour.
        """
        from app.generators.base import GenerationResult

        self.calls += 1
        if self.behaviour == "refuse":
            return GenerationResult(False, "", [])
        if self.behaviour == "unknown_id":
            return GenerationResult(True, "Some answer.", ["c99"])  # not retrieved
        if self.behaviour == "empty":
            return GenerationResult(True, "   ", [chunks[0].chunk_id])
        if self.behaviour == "cite":
            return GenerationResult(True, "An answer.", [self.chunk_id])
        # answer with the best chunk, quoting its first sentence
        first = chunks[0]
        return GenerationResult(True, first.text.strip().split("\n")[0][:200], [first.chunk_id])


@pytest.fixture(scope="module")
def client():
    """Real app, real lifespan, real index — only the generator is stubbed.

    `app.main.build_generator` is patched rather than the pipeline being injected,
    so the lifespan code path itself is exercised (including its ordering).
    """
    from app import main

    original = main.build_generator
    main.build_generator = lambda: StubGenerator()  # no key, no network
    try:
        with TestClient(main.app) as c:
            yield c
    finally:
        main.build_generator = original


def _shape(resp):
    """Assert the response matches the contract and return the parsed body.

    Args:
        resp: Response from ``POST /ask``.

    Returns:
        The decoded JSON body, as a dict.

    Raises:
        AssertionError: If keys, types, or the answered/citations pairing are wrong.
    """
    body = resp.json()
    assert set(body) == {"question", "answered", "answer", "citations"}
    assert isinstance(body["answered"], bool)
    assert isinstance(body["answer"], str)
    assert isinstance(body["citations"], list)
    if body["answered"]:
        assert len(body["citations"]) >= 1
        for c in body["citations"]:
            assert set(c) == {"doc_id", "section", "quote"}
            assert isinstance(c["section"], str)
            assert c["quote"].strip()
    else:
        assert body["citations"] == []
    return body


def test_health_is_exactly_the_contract_body(client):
    """``GET /health`` returns 200 and exactly ``{"status": "ok"}``.

    Args:
        client: Test client bound to the real application.
    """
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_answered_shape_and_verbatim_quote(client):
    """An answered response has the contract shape and quotes the source verbatim.

    The comparison ignores markdown symbols and whitespace, which is the tolerance
    the contract allows.

    Args:
        client: Test client bound to the real application.
    """
    q = "How much paternity leave do I get?"
    r = client.post("/ask", json={"question": q})
    assert r.status_code == 200
    body = _shape(r)
    assert body["answered"] is True
    assert body["question"] == q
    for c in body["citations"]:
        raw = (Path("policies") / f"{c['doc_id']}.md").read_text(encoding="utf-8")

        def normalise(s):
            """Strip markdown decoration and whitespace before comparing.

            Args:
                s: Text to normalise.

            Returns:
                The text with markdown symbols and all spacing removed.
            """
            return "".join(s.replace("*", "").replace("#", "").replace("-", "").split())

        assert normalise(c["quote"]) in normalise(raw), c


def test_question_echoed_exactly(client):
    """The question is echoed back unchanged, including trailing whitespace.

    Args:
        client: Test client bound to the real application.
    """
    q = "How much paternity leave do I get?   "  # trailing spaces preserved
    body = client.post("/ask", json={"question": q}).json()
    assert body["question"] == q


# ── gate: refusal happens before the generator is ever called ────────────
@pytest.mark.parametrize(
    "question",
    [
        "What percentage of my salary does the company contribute to my pension?",
        "Can I bring my dog to the office?",
        "What is the vesting schedule for employee stock options?",
    ],
)
def test_refusals_never_reach_the_generator(question):
    """A question the corpus cannot answer is refused without calling the generator.

    Args:
        question: An unanswerable question, supplied by parametrisation.
    """
    from app.generators import build_generator  # noqa: F401  (kept for symmetry)
    from app.index import Encoder, Index
    from app.pipeline import Pipeline

    encoder = Encoder()
    index = Index.build(encoder)
    stub = StubGenerator()
    pipe = Pipeline(index, encoder, stub)
    ans = pipe.ask(question)
    assert ans.answered is False
    assert ans.answer == REFUSAL
    assert ans.citations == []
    assert stub.calls == 0, "a refused question must not cost a model call"


# ── validation errors ────────────────────────────────────────────────────
def test_empty_question_is_422_error_shape(client):
    """An empty question returns 422 with a single ``error`` key.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", json={"question": ""})
    assert r.status_code == 422
    assert set(r.json()) == {"error"}


def test_whitespace_question_is_422(client):
    """A whitespace-only question is rejected rather than sent to the model.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", json={"question": "    "})
    assert r.status_code == 422
    assert "error" in r.json()


def test_too_long_is_422(client):
    """A question over 1000 characters is rejected with the documented message.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", json={"question": "a" * 1001})
    assert r.status_code == 422
    assert r.json()["error"] == "question must be at most 1000 characters"


def test_exactly_1000_chars_is_accepted(client):
    """The length limit is inclusive: exactly 1000 characters is accepted.

    Args:
        client: Test client bound to the real application.
    """
    q = ("How many days of annual leave do I get?" + " " * 1000)[:1000]
    assert len(q) == 1000
    assert client.post("/ask", json={"question": q}).status_code == 200


def test_missing_field_is_422(client):
    """A body with no ``question`` field returns 422 and says so.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", json={})
    assert r.status_code == 422
    assert r.json()["error"] == "question is required"


def test_wrong_type_is_422(client):
    """A non-string question is rejected rather than coerced.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", json={"question": 123})
    assert r.status_code == 422
    assert "error" in r.json()


def test_invalid_json_is_json_error(client):
    """Malformed JSON returns a JSON error body, not FastAPI's default shape.

    Args:
        client: Test client bound to the real application.
    """
    r = client.post("/ask", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert "error" in r.json()


def test_unknown_path_is_json_not_html(client):
    """An unknown path returns 404 with a JSON body.

    Args:
        client: Test client bound to the real application.
    """
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")
    assert "error" in r.json()


def test_bad_method_is_json(client):
    """A wrong method on a known path returns JSON, not the framework's page.

    Args:
        client: Test client bound to the real application.
    """
    r = client.get("/ask")
    assert r.status_code == 405
    assert "error" in r.json()


# ── response invariants ──────────────────────────────────────────────────
def test_unknown_chunk_id_is_a_500_not_a_wrong_citation():
    """A generator that cites something it wasn't given must not be trusted."""
    from app.index import Encoder, Index
    from app.pipeline import Pipeline, ResponseInvariantError

    encoder = Encoder()
    index = Index.build(encoder)
    pipe = Pipeline(index, encoder, StubGenerator(behaviour="unknown_id"))
    with pytest.raises(ResponseInvariantError):
        pipe.ask("How many days of annual leave do I get?")


def test_citation_scope_is_exactly_the_retrieved_window():
    """Citations may only name chunks the generator was actually shown.

    Regression guard: the pipeline used to run a second, wider retrieval (k=10) left
    over from the removed numeric module, and validated citations against *that* set
    rather than against the chunks in the prompt. A chunk outside TOP_K was therefore
    accepted as a citation even though the model never saw it.
    """
    from app import config
    from app.index import Encoder, Index
    from app.pipeline import Pipeline, ResponseInvariantError
    from app.retriever import Retriever

    encoder = Encoder()
    index = Index.build(encoder)
    question = "How many days of annual leave do I get?"
    retriever = Retriever(index, encoder)

    shown = [c for c, _ in retriever.retrieve(question)]
    assert len(shown) == config.settings.top_k

    # The first chunk *just* outside the window: rank top_k + 1. This is the exact
    # chunk the old k=10 scope wrongly accepted, so the test discriminates between
    # the two implementations.
    one_past = retriever.retrieve(question, k=config.settings.top_k + 1)
    outsider = one_past[-1][0]
    assert outsider.chunk_id not in {c.chunk_id for c in shown}

    pipe = Pipeline(index, encoder, StubGenerator(behaviour="cite", chunk_id=outsider.chunk_id))
    with pytest.raises(ResponseInvariantError):
        pipe.ask(question)

    # ...and a chunk inside the window is still accepted.
    insider = shown[0].chunk_id
    pipe = Pipeline(index, encoder, StubGenerator(behaviour="cite", chunk_id=insider))
    assert pipe.ask(question).answered is True


def test_empty_answer_text_is_a_500():
    """An ``answered`` result with blank prose is a 500, never an empty citation."""
    from app.index import Encoder, Index
    from app.pipeline import Pipeline, ResponseInvariantError

    encoder = Encoder()
    index = Index.build(encoder)
    pipe = Pipeline(index, encoder, StubGenerator(behaviour="empty"))
    with pytest.raises(ResponseInvariantError):
        pipe.ask("How many days of annual leave do I get?")


def test_generators_own_refusal_becomes_contract_refusal():
    """When the generator declines, the fixed refusal sentence is used verbatim."""
    from app.index import Encoder, Index
    from app.pipeline import Pipeline

    encoder = Encoder()
    index = Index.build(encoder)
    pipe = Pipeline(index, encoder, StubGenerator(behaviour="refuse"))
    ans = pipe.ask("How many days of annual leave do I get?")
    assert ans.answered is False
    assert ans.answer == REFUSAL
    assert ans.citations == []


# ── startup requires a key ───────────────────────────────────────────────
def test_build_generator_requires_a_key(monkeypatch):
    """Building the generator without a key raises rather than degrading silently.

    Args:
        monkeypatch: Pytest fixture used to replace the frozen settings object.
    """
    import dataclasses

    from app import config
    from app.generators import GeneratorError, build_generator

    # Settings is frozen, so replace the module attribute rather than the field
    keyless = dataclasses.replace(config.settings, gemini_api_key="")
    monkeypatch.setattr(config, "settings", keyless)
    with pytest.raises(GeneratorError):
        build_generator()


# ── eval harness: failures must be explained ─────────────────────────────
def test_failure_outcomes_require_a_note():
    """`correct` and `correct_refusal` are successes; everything else needs a note."""
    import io
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    import run_eval

    assert {"correct", "correct_refusal"} == run_eval.NO_NOTE_NEEDED
    assert set(run_eval.OUTCOMES.values()) == {
        "correct",
        "partially_correct",
        "incorrect",
        "correct_refusal",
        "wrong_refusal",
        "missed_refusal",
    }

    def answer_with(inputs):
        """Run ``ask_outcome`` against scripted stdin input.

        Args:
            inputs: Lines to feed, as if typed at the prompt.

        Returns:
            The ``(outcome, notes)`` pair the harness produced.
        """
        sys.stdin = io.StringIO("\n".join(inputs) + "\n")
        return run_eval.ask_outcome()

    # successes need no note
    assert answer_with(["1"]) == ("correct", "")
    assert answer_with(["4"]) == ("correct_refusal", "")

    # a failure re-prompts until a non-empty note is given
    assert answer_with(["5", "", "   ", "refused despite the answer being present"]) == (
        "wrong_refusal",
        "refused despite the answer being present",
    )
    assert answer_with(["3", "cited the wrong section"]) == ("incorrect", "cited the wrong section")


def test_eval_reports_unreachable_server_without_a_traceback():
    """Pointing the harness at a dead server must print FATAL, not a stack trace.

    `eval/run_eval.py` probes /health before the first question. That probe used to
    raise `httpx2.ConnectError` straight out of `main()`, so a reviewer who forgot to
    start the service got a Python traceback instead of being told what to do.
    """
    import socket
    import subprocess

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # the port is now (almost certainly) closed

    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [
            sys.executable,
            str(root / "eval" / "run_eval.py"),
            "--base-url",
            f"http://127.0.0.1:{port}",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "FATAL" in result.stderr
    assert "cannot reach" in result.stderr
    assert "Traceback" not in result.stderr
