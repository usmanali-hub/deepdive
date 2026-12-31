"""Hand-written Okapi BM25 over a small document corpus.

Linear scan over per-document term counters: correct and fast enough at
corpus sizes this project targets (tens to a few thousand short documents),
and honest about needing posting lists well before 100k documents.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Document
from .tokenize import content_tokens


@dataclass(frozen=True)
class ScoredDoc:
    doc: Document
    score: float


class BM25Index:
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75,
                 title_weight: int = 3) -> None:
        if not docs:
            raise ValueError("BM25Index needs at least one document")
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        df: Counter[str] = Counter()
        for doc in self.docs:
            # Title terms are repeated so a document *about* X outranks one
            # that merely mentions X in passing.
            tokens = content_tokens(doc.title) * title_weight + content_tokens(doc.text)
            tf = Counter(tokens)
            self._tf.append(tf)
            self._len.append(len(tokens))
            df.update(tf.keys())
        self._avg_len = sum(self._len) / len(self._len)
        n = len(self.docs)
        # Robertson/Spärck Jones idf with +0.5 smoothing, floored at a small
        # positive value so a term in every document still contributes ~0
        # rather than a negative score.
        self._idf = {
            term: max(math.log(1.0 + (n - count + 0.5) / (count + 0.5)), 1e-6)
            for term, count in df.items()
        }

    def __len__(self) -> int:
        return len(self.docs)

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def vocabulary(self) -> set[str]:
        return set(self._idf)

    def score(self, query: str, index: int) -> float:
        tf = self._tf[index]
        doc_len = self._len[index]
        norm = 1.0 - self.b + self.b * (doc_len / self._avg_len if self._avg_len else 1.0)
        total = 0.0
        for term in set(content_tokens(query)):
            freq = tf.get(term, 0)
            if not freq:
                continue
            total += self._idf.get(term, 0.0) * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)
        return total

    def search(self, query: str, k: int = 5) -> list[ScoredDoc]:
        """Top-k documents with score > 0, best first. Ties break by doc id
        so results are deterministic across runs."""
        if k <= 0:
            return []
        scored = [
            ScoredDoc(doc=self.docs[i], score=self.score(query, i))
            for i in range(len(self.docs))
        ]
        scored = [s for s in scored if s.score > 0.0]
        scored.sort(key=lambda s: (-s.score, s.doc.id))
        return scored[:k]
