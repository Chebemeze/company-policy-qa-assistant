# Where the assistant failed, what I would improve, and known limitations

## Where it failed

**The arithmetic question.** The certification question asks what an employee owes
after resigning, given a company-paid certification costing NGN 300,000. The answer is
NGN 150,000 — a figure that appears nowhere in the corpus. An early version produced a
fluent, correctly cited answer that restated the repayment rule and never stated the
amount: precisely the failure the evaluation exists to catch, and one that would have
been graded `partially_correct`.

The cause was not retrieval. Both required sections were retrieved and cited correctly.
The cause was the system prompt. One rule told the model to copy figures exactly as
written and never invent numbers; another told it to answer the question asked. A figure
that has to be computed is, on a literal reading, invented. The instruction written to
prevent hallucination was preventing arithmetic, and the model obeyed it.

The fix was a narrow exception: a figure may be computed when the question asks for one
the context does not state directly, provided the arithmetic is shown in parentheses.
It remains checkable because both operands appear in the cited section.

**Retrieval of two-part questions.** The hotel question asks two things — whether
NGN 70,000 is within the domestic limit, and who must approve the claim. The two facts
live in different documents. At a window of four only the first was retrieved; the
approval section ranked sixth. Section-level recall over the answerable questions was
11 of 12 at windows of three, four and five, and 12 of 12 at six, which is why the
window is six.

That is a measurement, not a fix. A single embedding has to represent both intents and
lands between them. Widening the window retrieved the section; it did not make the
ranking correct.

## What I would improve

**Check the answer against the quote, not only the quote.** The pipeline guarantees
citations are real — quotes are sliced from the source file by character offset, so a
fabricated citation is impossible. It does not check that the prose accurately describes
the section it cites. A model could cite the right section and misstate it, and nothing
would notice. A natural-language-inference check between each answer sentence and its
cited quote is the highest-value addition available.

**Put arithmetic back under test.** Removing the numeric module deleted a deterministic
calculator and left the multiplication to the model. It was correct in the recorded run,
but correctness now rests on the model rather than on code, and a confident wrong figure
would carry a perfect citation. A validator that recomputes any figure stated in an
answer from the figures in the cited block would restore the guarantee without
reintroducing a second generator.

**Decompose two-part questions before retrieval.** Splitting the question first returned
the approval section at rank three rather than six. It needs a splitting heuristic, which
is itself a guess, so it was not shipped — but it is the correct fix for the ranking
problem above rather than a wider window.

**Enforce the latency budget absolutely.** The provider call times out at 20 seconds
with one retry, so the worst case is about 43 seconds against the contract's 60. Nothing
enforces 60 seconds on the server side, and a provider that trickles bytes could exceed
it.

## Known limitations

**The thresholds are calibrated on the questions being graded.** The cosine floor of
0.42 and the coverage floor of 0.70 separate the fifteen evaluation questions cleanly:
answerable questions score at least 0.437, refusable ones at most 0.395. The margin is
0.042. Those same fifteen questions are the ones scored, so the numbers demonstrate
separation, not generalization. Two questions moving slightly closer together would
change the refusal behaviour.

**Refusal is lexical as well as semantic.** Coverage measures whether the question's
content words appear anywhere in the corpus. A question phrased with a synonym the
corpus never uses — asking about "holiday" rather than "annual leave" — risks a wrong
refusal.

**Near-miss topics cannot be separated by cosine alone.** "Housing allowance" and "home
working allowance" differ by 0.0019. No threshold splits them. What keeps such questions
answerable is the coverage signal, and what keeps genuinely absent topics refused is the
cosine signal; neither is sufficient alone.

**Citations are section-level.** A quote is the whole section, not the sentence that
answers the question. Accurate, and it leaves the reader to scan.

**Single turn only.** There is no conversation state, so a follow-up such as "what about
part-time staff?" has no referent and will not be resolved against the previous question.
