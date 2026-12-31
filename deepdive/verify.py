"""Citation verification: is a claim actually supported by its citation?

A claim passes only if all of these hold against the *cited sentence*:

1. Support ratio: at least ``min_support`` of the claim's distinct content
   tokens appear in the cited sentence.
2. Numbers: every numeric literal in the claim appears verbatim in the
   cited sentence. Numbers are where synthesized claims drift first, so
   they get an exact-match rule instead of the ratio.
3. No empty claims: a claim with no content tokens is never supported.

This is lexical support checking, not entailment. It catches under-cited
merged claims, copied figures from the wrong source, and invented terms.
It cannot catch a claim that reuses the source's words to say the opposite
("does not reduce" vs "does reduce" shares almost every token) — that
limit is named in the README rather than papered over.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokenize import content_token_set, numbers

DEFAULT_MIN_SUPPORT = 0.8


@dataclass(frozen=True)
class Claim:
    text: str
    doc_id: str
    cited_sentence: str

    def citation(self) -> str:
        return f"[{self.doc_id}]"

    def render(self) -> str:
        return f"{self.text} {self.citation()}"


@dataclass(frozen=True)
class Verdict:
    supported: bool
    support_ratio: float
    missing_tokens: tuple[str, ...] = ()
    missing_numbers: tuple[str, ...] = ()
    reason: str = ""


def verify_claim(claim: Claim, min_support: float = DEFAULT_MIN_SUPPORT) -> Verdict:
    claim_tokens = content_token_set(claim.text)
    if not claim_tokens:
        return Verdict(False, 0.0, reason="claim has no content tokens")
    cited_tokens = content_token_set(claim.cited_sentence)
    missing = tuple(sorted(claim_tokens - cited_tokens))
    ratio = 1.0 - len(missing) / len(claim_tokens)
    cited_numbers = set(numbers(claim.cited_sentence))
    missing_numbers = tuple(n for n in numbers(claim.text) if n not in cited_numbers)
    if missing_numbers:
        return Verdict(
            False, ratio, missing, missing_numbers,
            reason=f"numbers not in cited sentence: {', '.join(missing_numbers)}",
        )
    if ratio < min_support:
        return Verdict(
            False, ratio, missing, (),
            reason=f"support ratio {ratio:.2f} below {min_support:.2f}",
        )
    return Verdict(True, ratio, missing, (), reason="supported")
