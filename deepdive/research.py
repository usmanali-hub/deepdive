"""The research pipeline: decompose -> retrieve -> claim -> verify -> report.

Claim synthesis is rule-based and deliberately fallible in the way real
synthesizers are: when a second retrieved sentence looks relevant, the
synthesizer merges it into the claim ("Additionally, ...") but cites only
the primary source. That under-cited merge is exactly what the citation
verifier exists to catch. With the verifier on, a rejected merge falls
back to the single supported sentence; with it off (the baseline), the
under-cited claim is emitted as-is so the evaluation can count it.

Abstention is a first-class output: a sub-question whose best document
covers too little of its vocabulary, or whose best sentence shares too
few terms, gets an explicit "insufficient evidence" section instead of
the least-bad match dressed up as an answer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .bm25 import BM25Index, ScoredDoc
from .corpus import CORPUS, Document
from .decompose import decompose
from .tokenize import content_token_set, numbers, split_sentences
from .verify import Claim, Verdict, verify_claim

# Words the synthesizer itself adds; excluded from verifier accounting by
# construction because "additionally" is a stopword-adjacent connector the
# claim builder owns. It is NOT in STOPWORDS, so merged claims carry one
# extra unsupported token on top of the merged sentence's tokens.
MERGE_CONNECTOR = "Additionally,"


@dataclass
class Section:
    sub_question: str
    claims: list[Claim] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str = ""
    retrieved: list[ScoredDoc] = field(default_factory=list)
    dropped: list[tuple[Claim, Verdict]] = field(default_factory=list)


@dataclass
class Report:
    question: str
    sections: list[Section] = field(default_factory=list)

    @property
    def claims(self) -> list[Claim]:
        return [c for s in self.sections for c in s.claims]

    @property
    def dropped_claims(self) -> list[tuple[Claim, Verdict]]:
        return [d for s in self.sections for d in s.dropped]

    def render(self) -> str:
        lines = [
            f"# Research report: {self.question}",
            "",
            "Corpus: synthetic fixture documents written for this project; "
            "figures are illustrative, not real-world measurements. "
            "Every claim carries a [doc_id] citation to its source sentence.",
            "",
        ]
        for section in self.sections:
            lines.append(f"## {section.sub_question}")
            lines.append("")
            if section.abstained:
                lines.append(
                    f"Insufficient evidence in the corpus to answer this "
                    f"sub-question ({section.abstain_reason}). No claim is made."
                )
            else:
                for claim in section.claims:
                    lines.append(f"- {claim.render()}")
            lines.append("")
        if self.dropped_claims:
            lines.append("## Claims dropped by the citation verifier")
            lines.append("")
            for claim, verdict in self.dropped_claims:
                lines.append(
                    f"- Dropped under-cited claim citing {claim.citation()}: "
                    f"{verdict.reason} (support ratio {verdict.support_ratio:.2f})."
                )
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"


@dataclass(frozen=True)
class _SentenceCandidate:
    doc: Document
    sentence: str
    overlap: int
    doc_score: float


class ResearchAgent:
    def __init__(
        self,
        docs: list[Document] | None = None,
        *,
        use_decomposition: bool = True,
        use_verifier: bool = True,
        max_claims: int = 1,
        top_k: int = 5,
        min_coverage: float = 0.45,
        min_sentence_overlap: int = 2,
        min_score: float = 1.0,
    ) -> None:
        self.docs = list(docs) if docs is not None else list(CORPUS)
        self.index = BM25Index(self.docs)
        self.use_decomposition = use_decomposition
        self.use_verifier = use_verifier
        # max_claims > 1 is the single-query baseline's shape: one claim
        # per top retrieved document, no per-sub-question targeting.
        self.max_claims = max_claims
        self.top_k = top_k
        self.min_coverage = min_coverage
        self.min_sentence_overlap = min_sentence_overlap
        self.min_score = min_score

    # -- retrieval helpers -------------------------------------------------
    def retrieve(self, query: str, k: int | None = None) -> list[ScoredDoc]:
        return self.index.search(query, k=self.top_k if k is None else k)

    def _sentence_candidates(
        self, sub_question: str, retrieved: list[ScoredDoc]
    ) -> list[_SentenceCandidate]:
        q_terms = content_token_set(sub_question)
        candidates: list[_SentenceCandidate] = []
        for scored in retrieved[:3]:
            for sentence in split_sentences(scored.doc.text):
                overlap = len(q_terms & content_token_set(sentence))
                candidates.append(
                    _SentenceCandidate(scored.doc, sentence, overlap, scored.score)
                )
        # On overlap ties prefer a figure-bearing sentence: research claims
        # usually turn on the number, not the qualitative restatement.
        candidates.sort(
            key=lambda c: (-c.overlap, -c.doc_score, -bool(numbers(c.sentence)), c.doc.id, c.sentence)
        )
        return candidates

    # -- claim synthesis -----------------------------------------------------
    @staticmethod
    def _synthesize(best: _SentenceCandidate, second: _SentenceCandidate | None) -> Claim:
        """Merge a relevant second sentence into the claim, citing only the
        primary source. This is the synthesizer failure mode the verifier
        guards against; it is labelled as such, not hidden."""
        if second is not None and second.doc.id != best.doc.id and second.overlap >= 2:
            merged_text = second.sentence[0].lower() + second.sentence[1:]
            return Claim(
                text=f"{best.sentence} {MERGE_CONNECTOR} {merged_text}",
                doc_id=best.doc.id,
                cited_sentence=best.sentence,
            )
        return Claim(text=best.sentence, doc_id=best.doc.id, cited_sentence=best.sentence)

    # -- main entry ----------------------------------------------------------
    def research(self, question: str) -> Report:
        sub_questions = decompose(question) if self.use_decomposition else (
            [question.strip()] if question.strip() else []
        )
        report = Report(question=question)
        for sub_q in sub_questions:
            report.sections.append(self._research_one(sub_q))
        return report

    def _research_one(self, sub_question: str) -> Section:
        retrieved = self.retrieve(sub_question)
        section = Section(sub_question=sub_question, retrieved=retrieved)
        q_terms = content_token_set(sub_question)
        if not retrieved or not q_terms:
            section.abstained = True
            section.abstain_reason = "no document shares vocabulary with the sub-question"
            return section
        best_doc = retrieved[0]
        doc_terms = content_token_set(best_doc.doc.title + " " + best_doc.doc.text)
        coverage = len(q_terms & doc_terms) / len(q_terms)
        if best_doc.score < self.min_score or coverage < self.min_coverage:
            section.abstained = True
            section.abstain_reason = (
                f"best match {best_doc.doc.id} covers {coverage:.0%} of sub-question "
                f"terms (threshold {self.min_coverage:.0%}), score {best_doc.score:.2f}"
            )
            return section
        candidates = self._sentence_candidates(sub_question, retrieved)
        if not candidates or candidates[0].overlap < self.min_sentence_overlap:
            section.abstained = True
            section.abstain_reason = "no source sentence shares enough terms with the sub-question"
            return section
        if self.max_claims > 1:
            seen: set[str] = set()
            for cand in candidates:
                if cand.doc.id in seen or len(section.claims) >= self.max_claims:
                    continue
                seen.add(cand.doc.id)
                claim = Claim(text=cand.sentence, doc_id=cand.doc.id,
                              cited_sentence=cand.sentence)
                if self.use_verifier and not verify_claim(claim).supported:
                    section.dropped.append((claim, verify_claim(claim)))
                    continue
                section.claims.append(claim)
            return section
        best = candidates[0]
        second = next((c for c in candidates[1:] if c.doc.id != best.doc.id), None)
        claim = self._synthesize(best, second)
        if self.use_verifier:
            verdict = verify_claim(claim)
            if not verdict.supported:
                section.dropped.append((claim, verdict))
                fallback = Claim(
                    text=best.sentence, doc_id=best.doc.id, cited_sentence=best.sentence
                )
                fallback_verdict = verify_claim(fallback)
                if fallback_verdict.supported:
                    section.claims.append(fallback)
                else:  # pragma: no cover - verbatim sentence always supports itself
                    section.dropped.append((fallback, fallback_verdict))
                    section.abstained = True
                    section.abstain_reason = "no claim survived citation verification"
                return section
        section.claims.append(claim)
        return section
