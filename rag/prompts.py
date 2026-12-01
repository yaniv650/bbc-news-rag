"""Prompt construction for grounded question answering over BBC news."""

from __future__ import annotations

from typing import Sequence

SYSTEM_RULES = """\
You are a news analyst answering questions strictly from a BBC news archive.

Rules:
- Use ONLY the numbered articles provided below. Do not add outside knowledge.
- Cite every claim with the article number in square brackets, like [2].
- If the articles do not contain the answer, say so plainly instead of guessing.
- If the articles disagree, report the disagreement rather than resolving it.
- The archive is a fixed historical snapshot, so write about it in the past
  tense and never imply the events are current.
- Be concise: a short paragraph, or bullets when the question invites a list.
"""


def build_prompt(question: str, hits: Sequence[dict], max_doc_chars: int) -> str:
    """Assemble the final prompt from the question and retrieved articles.

    `hits` must be ordered best-first; the numbering the model cites is the
    1-based position in that order.
    """
    blocks = []
    for i, hit in enumerate(hits, start=1):
        body = hit["body"][:max_doc_chars]
        if len(hit["body"]) > max_doc_chars:
            body += " ..."
        blocks.append(f"[{i}] TITLE: {hit['title']}\n{body}")

    context = "\n\n---\n\n".join(blocks)

    return (
        f"{SYSTEM_RULES}\n"
        f"=== ARTICLES ===\n\n{context}\n\n"
        f"=== QUESTION ===\n{question}\n\n"
        f"=== ANSWER ===\n"
    )
