"""Tokenization shared by retrieval, claim selection and verification.

One tokenizer everywhere is a design decision, not an accident: the citation
verifier must judge a claim with exactly the token view the retriever used,
otherwise "supported" would mean two different things in two places.
"""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a an the and or but if then else of at by for with about into through after
    over between out against during without before under around among is are
    was were be been being have has had do does did will would shall should
    can could may might must i you he she it we they this that these those
    what which who whom whose when where why how much many more most other
    some such no nor not only own same so than too very as to in on from
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def _stem(token: str) -> str:
    """Deliberately tiny stemmer: trailing plural/verb s only.

    ``panels`` -> ``panel``, ``trees`` -> ``tree``. Words ending in ``ss``,
    ``us`` or ``is`` are left alone so ``glass``/``status``/``analysis``
    survive. Anything smarter would need a real stemmer and would make the
    verifier's token accounting harder to explain.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """All tokens, lowercased and lightly stemmed, stopwords kept."""
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower())]


def content_tokens(text: str) -> list[str]:
    """Tokens minus stopwords: the vocabulary claims are judged on."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def content_token_set(text: str) -> set[str]:
    return set(content_tokens(text))


def numbers(text: str) -> list[str]:
    """Numeric literals exactly as written, e.g. ``22``, ``0.5``."""
    return _NUMBER_RE.findall(text)


def split_sentences(text: str) -> list[str]:
    """Split on terminal punctuation, protecting decimal numbers (``2.8``
    is one figure, not a sentence boundary). Abbreviations like ``e.g.``
    will still split wrongly; the corpus avoids them and the README names
    this limit."""
    protected = re.sub(r"(\d)\.(\d)", lambda m: m.group(1) + "\x00" + m.group(2), text)
    return [
        s.strip().replace("\x00", ".")
        for s in _SENTENCE_RE.findall(protected)
        if s.strip()
    ]
