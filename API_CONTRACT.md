# API Contract — Project 1: Company Policy Q&A Assistant

Your service must follow this contract exactly. We run every submission ourselves and test it the
same way, so a different request or response shape will fail our tests even if the answers are good.

Mandatory requirements. A submission is not graded if:
- the service cannot be started by following your README, or does not follow this contract; or
- any API key, token or password appears anywhere in the repository, including the Git history.
  Read keys from environment variables and include a .env.example file.

## 1. Running the service
- The service listens on port 8000 by default (make it configurable with an environment variable).
- All requests and responses use Content-Type: application/json.
- Each request must return within 60 seconds.
- Your README must show how to start the service in a few commands.

## 2. GET /health
Response 200: { "status": "ok" }

## 3. POST /ask
Request: { "question": "How much paternity leave do I get?" }
| Field | Type | Required | Rules |
| question | string | yes | 1–1000 characters |

Response 200 — answered:
{ "question": "...", "answered": true, "answer": "...", "citations": [ { "doc_id": "...", "section": "...", "quote": "..." } ] }

Response 200 — refused:
{ "question": "...", "answered": false, "answer": "The policy documents do not contain information about this.", "citations": [] }

Fields: answered bool; citations >=1 when true, [] when false; doc_id = filename without .md;
section = top-level section number from the document heading (e.g. "4" for ## 4. Accommodation);
quote = text copied exactly from that document (markdown symbols and extra spaces ignored in the check).

Errors: 422 (or 400) for missing/empty/too long -> { "error": "<short message>" };
500 for internal failure -> { "error": "..." }.
A failed request must return an error status. It must not return 200 with answered:false.

## 4. Results file
results.csv columns: id, question, answered, answer, citations (doc_id#section joined by ;), outcome
(correct | partially_correct | incorrect | correct_refusal | wrong_refusal | missed_refusal), notes.
At the end of the README, give the summary counts. We re-grade your results ourselves. Honest
reporting of failures counts in your favour.
