#!/usr/bin/env python3
"""Interactive evaluation harness.

For every question it asks the running service, prints everything needed to
judge the answer, and waits for YOU to choose the outcome. The verdict is
written to results.csv immediately, so quitting or crashing never loses work
and the next run resumes at the first unanswered question.

    python eval/run_eval.py                       # resume from localhost:8000
    python eval/run_eval.py --fresh               # discard existing rows
    python eval/run_eval.py --base-url http://host:8000

Outcomes, as defined in API_CONTRACT.md section 4:
    correct | partially_correct | incorrect |
    correct_refusal | wrong_refusal | missed_refusal

Example:
    $ python eval/run_eval.py --fresh
    Question 1/15  ·  id 1
    ...
    outcome [1-6] (q=quit, s=skip): 1
      saved 1 → correct

Exit code is 0 on a completed run, 1 if the service is unreachable or breaks the
response shape.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import httpx2

HERE = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = HERE / "test_questions.csv"
DEFAULT_OUT = HERE / "results.csv"

COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]

OUTCOMES = {
    "1": "correct",
    "2": "partially_correct",
    "3": "incorrect",
    "4": "correct_refusal",
    "5": "wrong_refusal",
    "6": "missed_refusal",
}

# A correct answer and a correct refusal are both successes; everything else is a
# failure and the brief requires failures to be explained in the notes column.
NO_NOTE_NEEDED = {"correct", "correct_refusal"}


def check_shape(body: dict, question: str) -> list[str]:
    """Check a response against the shape the contract requires.

    Args:
        body: Parsed JSON response from ``POST /ask``.
        question: The question that was sent, for the echo check.

    Returns:
        A list of human-readable problems. Empty means the response is valid and
        can be judged.
    """
    problems: list[str] = []
    if set(body) != {"question", "answered", "answer", "citations"}:
        problems.append(f"unexpected keys: {sorted(body)}")
    if body.get("question") != question:
        problems.append("question was not echoed exactly")
    if not isinstance(body.get("answered"), bool):
        problems.append("answered is not a boolean")
    if not isinstance(body.get("answer"), str):
        problems.append("answer is not a string")
    cites = body.get("citations")
    if not isinstance(cites, list):
        problems.append("citations is not a list")
        return problems
    if body.get("answered"):
        if not cites:
            problems.append("answered=true with empty citations")
        for c in cites:
            if set(c) != {"doc_id", "section", "quote"}:
                problems.append(f"citation keys wrong: {sorted(c)}")
            elif not isinstance(c["section"], str) or not c["section"]:
                problems.append("citation section is not a non-empty string")
            elif not c["quote"].strip():
                problems.append("citation quote is empty")
    elif cites:
        problems.append("answered=false with non-empty citations")
    return problems


def load_done(path: Path) -> dict[str, dict]:
    """Read verdicts already recorded by an earlier run.

    Only rows with an outcome count as done, so a partly written file resumes
    cleanly.

    Args:
        path: Path to ``results.csv``.

    Returns:
        Rows keyed by question id. Empty when the file does not exist.
    """
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["id"]: r for r in csv.DictReader(fh) if r.get("outcome")}


def write_rows(path: Path, rows: list[dict]) -> None:
    """Write every row to the results file, replacing it atomically.

    The file is rewritten in full on each verdict: at fifteen rows that is cheap,
    and it keeps row order stable. Writing to a temporary file first means an
    interrupted run cannot leave a half-written CSV behind.

    Args:
        path: Destination CSV path.
        rows: Rows in the contract's column order.

    Returns:
        None.
    """
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def print_evidence(qid: str, question: str, body: dict, index: int, total: int) -> None:
    """Print the response exactly as ``POST /ask`` returns it in the API docs.

    The reader is judging whether the JSON is correct, so they are shown the JSON
    rather than a re-rendering of it: prose fields, citation counts and truncated
    quotes all hide the defects this harness exists to catch. Nothing is elided,
    which matters because a quote shortened to 300 characters cannot be checked
    against the policy text.

    The verdict menu is printed afterwards, so that a long response body cannot
    push the prompt off the top of the terminal.

    Args:
        qid: Question id.
        question: The question text.
        body: Parsed response from ``POST /ask``.
        index: One-based position of this question in the run.
        total: Total number of questions in the run.

    Returns:
        None.
    """
    line = "─" * 74
    print(f"\n{line}")
    print(f"Question {index}/{total}  ·  id {qid}")
    print(line)
    print(f"Q: {question}")
    # The exact envelope the endpoint returns — same keys, same order.
    print("\nResponse body (200):")
    print(json.dumps(body, indent=2, ensure_ascii=False))
    if not body.get("answered"):
        print("\n  REFUSAL — answered is false; citations must be empty.")
    print()


def ask_outcome() -> tuple[str, str]:
    """Ask the user to judge the current answer.

    A failure — anything other than ``correct`` or ``correct_refusal`` — cannot be
    recorded without a note. The brief asks for failures to be explained, and an
    unexplained failure is indistinguishable from one nobody noticed.

    Returns:
        ``(outcome, notes)``. Both are empty strings when the user skips.

    Raises:
        KeyboardInterrupt: When the user quits.
    """
    menu = "   ".join(f"{k}={v}" for k, v in OUTCOMES.items())
    print(menu)
    while True:
        raw = input("outcome [1-6] (q=quit, s=skip): ").strip().lower()
        if raw in ("q", "quit"):
            raise KeyboardInterrupt
        if raw in ("s", "skip"):
            return "", ""
        if raw in OUTCOMES:
            outcome = OUTCOMES[raw]
            if outcome in NO_NOTE_NEEDED:
                return outcome, ""

            print("  a failure must be explained — this note is required")
            while True:
                notes = input("notes (why is this not correct?): ").strip()
                if notes:
                    return outcome, notes
                print("  notes cannot be empty. Type a reason, or press Ctrl-C to stop.")
        print(f"  '{raw}' is not one of 1-6.")


def summarise(rows: list[dict]) -> None:
    """Print outcome counts for a run.

    Args:
        rows: Result rows, judged or not.

    Returns:
        None.
    """
    counts: dict[str, int] = {}
    for r in rows:
        if r.get("outcome"):
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    judged = sum(counts.values())
    print(f"\n{'═' * 74}")
    print(f"judged {judged}/{len(rows)}")
    for name in OUTCOMES.values():
        if counts.get(name):
            print(f"  {name:<18} {counts[name]}")
    good = counts.get("correct", 0) + counts.get("correct_refusal", 0)
    print(f"\ncorrect + correct_refusal : {good}")
    print(f"failures                  : {judged - good}")
    if judged < len(rows):
        print(f"\n{len(rows) - judged} unanswered — run again to resume.")


def main() -> int:
    """Run the interactive evaluation.

    Returns:
        ``0`` when every question is judged and no contract violation was seen,
        ``1`` when the service is unreachable, returns a non-200, or breaks the
        response shape.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fresh", action="store_true", help="ignore existing results and start over")
    args = ap.parse_args()

    questions = list(csv.DictReader(args.questions.open(encoding="utf-8")))
    done = {} if args.fresh else load_done(args.out)

    if done:
        print(f"resuming: {len(done)} of {len(questions)} questions already judged in {args.out}")

    # Keep existing rows, including partial answers without an outcome, in order.
    by_id = {
        q["id"]: {
            "id": q["id"],
            "question": q["question"],
            "answered": "",
            "answer": "",
            "citations": "",
            "outcome": "",
            "notes": "",
        }
        for q in questions
    }
    for qid, row in done.items():
        if qid in by_id:
            by_id[qid] = {k: row.get(k, "") for k in COLUMNS}

    violations: list[str] = []

    with httpx2.Client(base_url=args.base_url, timeout=60.0) as client:
        try:
            health = client.get("/health")
        except httpx2.HTTPError as exc:
            # Report this as a single line: a traceback would make the reader work
            # out for themselves that nothing is listening on that address.
            print(
                f"FATAL: cannot reach {args.base_url}/health — {type(exc).__name__}: {exc}\n"
                f"       Start the service first (uvicorn app.main:app --port 8000), "
                f"or pass --base-url.",
                file=sys.stderr,
            )
            return 1

        if health.status_code != 200 or health.json() != {"status": "ok"}:
            print(f"FATAL: /health returned {health.status_code} {health.text}", file=sys.stderr)
            return 1

        for i, q in enumerate(questions, 1):
            qid, question = q["id"], q["question"]
            if by_id[qid].get("outcome"):
                continue

            resp = client.post("/ask", json={"question": question})
            if resp.status_code != 200:
                violations.append(f"Q{qid}: HTTP {resp.status_code} {resp.text[:120]}")
                continue
            body = resp.json()

            problems = check_shape(body, question)
            if problems:
                violations.append(f"Q{qid}: " + "; ".join(problems))

            print_evidence(qid, question, body, i, len(questions))
            try:
                outcome, notes = ask_outcome()
            except KeyboardInterrupt:
                print("\nstopped — everything judged so far is saved.")
                break

            if not outcome:  # skipped
                print(f"  skipped Q{qid} for now")
                continue

            by_id[qid] = {
                "id": qid,
                "question": question,
                "answered": str(body["answered"]).lower(),
                "answer": body["answer"],
                "citations": ";".join(f"{c['doc_id']}#{c['section']}" for c in body["citations"]),
                "outcome": outcome,
                "notes": notes,
            }
            write_rows(args.out, list(by_id.values()))  # saved after every verdict
            print(f"  saved Q{qid} → {outcome}")

    write_rows(args.out, list(by_id.values()))
    summarise(list(by_id.values()))
    print(f"\nwrote {args.out}")

    if violations:
        print("\nCONTRACT VIOLATIONS:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
