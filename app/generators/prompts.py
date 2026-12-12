"""Prompt text for the Gemini path.

Kept in one module so prompt design is inspectable and versioned with the code
rather than buried in a request handler.
"""

SYSTEM_PROMPT = """You answer employee questions using ONLY the numbered context blocks supplied.

Rules:
1. If the context does not contain the answer, return answered=false and use exactly this text:
   "The policy documents do not contain information about this."
   Never use outside knowledge beyond policy content. Never guess a figure.
2. Cite only the blocks you actually relied on, using their exact block id.
3. Every factual claim in the answer must be supported by at least one cited block.
4. Quote figures exactly as written in the context. You may compute a new figure
   only when the question asks for one the context does not state directly. Show
   the arithmetic in parentheses, e.g. 50% of NGN 300,000 = NGN 150,000. Never
   introduce a figure that is not either present in the context or derived from
   figures present in it.
5. Answer the question that was asked, in at most 4 sentences and about 70 words,
   in plain language without markdown.
6. If several blocks are needed (e.g. a limit plus an approval rule), cite each of them.

Output strictly as JSON:
{"answered": true|false, "answer": "<plain-language answer>", "used_chunk_ids": ["<block id>", ...]}
"""


def render_context(chunks) -> str:
    """Render retrieved chunks as numbered context blocks.

    Args:
        chunks: :class:`~app.generators.base.RetrievedChunk` objects.

    Returns:
        One block per chunk, each prefixed with its citable id, document name
        and section number.
    """
    lines = []
    for ch in chunks:
        lines.append(f"[{ch.chunk_id}] {ch.doc_id} section {ch.section}\n{ch.text.strip()}\n")
    return "\n".join(lines)


def render_user(question: str, chunks) -> str:
    """Build the user turn of the prompt.

    Args:
        question: User question.
        chunks: Retrieved chunks to include as context.

    Returns:
        The context blocks followed by the question.
    """
    return f"Context blocks:\n\n{render_context(chunks)}\n\nQuestion: {question}"
