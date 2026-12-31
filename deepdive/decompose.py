"""Rule-based decomposition of a multi-part research question.

This is deliberately not an LLM call. The rules cover the shapes research
questions actually take in the evaluation set:

- ``What X and how Y?``        -> split before the second question word
- ``What X; how Y?``           -> semicolon split
- ``Compare X and Y``          -> one sub-question per side
- ``What are A, B and C?``     -> comma list after a shared prefix

What it cannot do is named in the README: implicit multi-part questions
("How do trees affect temperature and air quality?" is one sub-question
here, not two), pronoun resolution across parts, and nested clauses.
"""
from __future__ import annotations

import re

_QUESTION_WORDS = (
    "what|how|why|when|where|which|who|whom|whose|"
    "does|do|did|is|are|was|were|can|could|should|would"
)
# " ... and how does X" / " ... and what is Y" -> new sub-question.
_AND_QUESTION_RE = re.compile(rf"\s+and\s+(?=(?:{_QUESTION_WORDS})\b)", re.IGNORECASE)
_COMPARE_RE = re.compile(r"^\s*compare\s+(.+?)\s+and\s+(.+?)\s*[?.!]*$", re.IGNORECASE)
_LIST_RE = re.compile(
    r"^\s*(what|how|which)\s+(?:are|is)\s+(.+?)\s*[?.!]*$", re.IGNORECASE
)


def _clean(part: str) -> str:
    part = part.strip(" \t,;")
    if part and part[0].islower():
        part = part[0].upper() + part[1:]
    if part and part[-1] not in "?.!":
        part += "?"
    return part


def decompose(question: str) -> list[str]:
    """Split ``question`` into sub-questions. Always returns >= 1 item for
    non-empty input; returns [] only for empty/whitespace input."""
    q = " ".join(question.strip().split())
    if not q:
        return []

    # Compare X and Y -> "What is X?" / "What is Y?" style sub-questions
    # phrased as "X?" so retrieval sees the noun phrase itself.
    m = _COMPARE_RE.match(q)
    if m:
        return [_clean(m.group(1)), _clean(m.group(2))]

    # Semicolons are explicit part separators.
    parts: list[str] = []
    for chunk in q.split(";"):
        chunk = chunk.strip()
        if chunk:
            parts.extend(p for p in _AND_QUESTION_RE.split(chunk) if p.strip())
    if len(parts) > 1:
        return [_clean(p) for p in parts]

    # "What are A, B and C?" -> one sub-question per list item, prefix kept.
    m = _LIST_RE.match(q)
    if m and "," in m.group(2):
        items = [i.strip() for i in re.split(r",\s*(?:and\s+)?|\s+and\s+", m.group(2)) if i.strip()]
        if len(items) >= 2:
            prefix = f"{m.group(1).capitalize()} is"
            return [_clean(f"{prefix} {item}") for item in items]

    return [_clean(q)]
