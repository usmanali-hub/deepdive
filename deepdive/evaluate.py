"""Labelled evaluation: full system vs two baselines on the same questions.

Systems compared, all on ``EVAL_SET`` over the same corpus:

- **deepdive**: decomposition + BM25 per sub-question + citation verifier.
- **single-query baseline**: no decomposition; one retrieval for the whole
  question, up to three claims (best sentence of each top document),
  verifier on. Its coverage gate is loosened to 0.30: the 0.45 gate is
  designed per sub-question, and applying it to a whole multi-part
  question makes the baseline abstain on entire questions, which would be
  a strawman. Isolates what decomposition buys.
- **no-verifier baseline**: decomposition + BM25, verifier off, so the
  synthesizer's under-cited merged claims are emitted as-is. Isolates
  what the verifier buys.

Metric definitions (gold = the labelled sub-question/document pairs):

- sub-question recall@3: gold document in the matched section's top-3
  retrieved documents, over answerable gold sub-questions.
- sub-answer coverage: matched section emitted a claim citing the gold
  document, over answerable gold sub-questions.
- citation coverage: emitted claims carrying a [doc_id] citation.
- citation precision (gold): emitted claims that both cite the gold
  document for their sub-question and pass independent re-verification
  against the cited sentence.
- unsupported claims: emitted claims failing re-verification, counted raw.
- abstention correctness: unanswerable gold sub-questions whose matched
  section abstained; false abstention is the same count over answerable
  sub-questions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from .evaldata import EVAL_SET, EvalQuestion
from .research import Report, ResearchAgent, Section
from .tokenize import content_token_set
from .verify import verify_claim


@dataclass
class Metrics:
    name: str
    questions: int = 0
    answerable_subqs: int = 0
    unanswerable_subqs: int = 0
    recall_at_3_hits: int = 0
    sub_answer_hits: int = 0
    claims: int = 0
    cited_claims: int = 0
    precise_claims: int = 0
    unsupported_claims: int = 0
    dropped_claims: int = 0
    abstention_correct: int = 0
    false_abstentions: int = 0
    latency_ms_per_question: float = 0.0

    @staticmethod
    def _pct(num: int, den: int) -> float:
        return 100.0 * num / den if den else 0.0

    @property
    def recall_at_3(self) -> float:
        return self._pct(self.recall_at_3_hits, self.answerable_subqs)

    @property
    def sub_answer_coverage(self) -> float:
        return self._pct(self.sub_answer_hits, self.answerable_subqs)

    @property
    def citation_coverage(self) -> float:
        return self._pct(self.cited_claims, self.claims)

    @property
    def citation_precision(self) -> float:
        return self._pct(self.precise_claims, self.claims)

    @property
    def abstention_correctness(self) -> float:
        return self._pct(self.abstention_correct, self.unanswerable_subqs)

    @property
    def false_abstention_rate(self) -> float:
        return self._pct(self.false_abstentions, self.answerable_subqs)


def _match_section(gold_text: str, report: Report) -> Section | None:
    """Best section for a gold sub-question by token Jaccard. Several gold
    sub-questions may match one section (that is how an unsplit implicit
    multi-part question shows up in the numbers)."""
    gold_terms = content_token_set(gold_text)
    best: Section | None = None
    best_score = 0.0
    for section in report.sections:
        terms = content_token_set(section.sub_question)
        union = gold_terms | terms
        score = len(gold_terms & terms) / len(union) if union else 0.0
        if score > best_score:
            best, best_score = section, score
    return best if best_score >= 0.15 else None


def evaluate_agent(name: str, agent: ResearchAgent,
                   questions: list[EvalQuestion] | None = None,
                   repeats: int = 10) -> Metrics:
    questions = EVAL_SET if questions is None else questions
    m = Metrics(name=name, questions=len(questions))
    reports: list[Report] = []
    start = time.perf_counter()
    for _ in range(repeats):
        reports = [agent.research(q.question) for q in questions]
    elapsed = time.perf_counter() - start
    m.latency_ms_per_question = elapsed * 1000.0 / (repeats * len(questions))

    for question, report in zip(questions, reports):
        gold_docs = {s.gold_doc for s in question.sub_questions if s.gold_doc}
        # Claim-level metrics. A claim is precise when it cites a gold
        # document for this question and independently re-verifies.
        for section in report.sections:
            for claim in section.claims:
                m.claims += 1
                if claim.citation() in claim.render():
                    m.cited_claims += 1
                supported = verify_claim(claim).supported
                if not supported:
                    m.unsupported_claims += 1
                if supported and claim.doc_id in gold_docs:
                    # For decomposed systems the claim must cite the gold
                    # doc of *its* sub-question, not just any gold doc of
                    # the question; check the matched gold sub-question.
                    matched_gold = [
                        s for s in question.sub_questions
                        if _match_section(s.text, report) is section
                    ]
                    if agent.use_decomposition:
                        if any(s.gold_doc == claim.doc_id for s in matched_gold):
                            m.precise_claims += 1
                    else:
                        m.precise_claims += 1
        m.dropped_claims += len(report.dropped_claims)
        # Sub-question-level metrics.
        for gold in question.sub_questions:
            section = _match_section(gold.text, report)
            if gold.gold_doc is None:
                m.unanswerable_subqs += 1
                if section is not None and section.abstained:
                    m.abstention_correct += 1
                continue
            m.answerable_subqs += 1
            if section is None:
                m.false_abstentions += 1
                continue
            if gold.gold_doc in [s.doc.id for s in section.retrieved[:3]]:
                m.recall_at_3_hits += 1
            if any(c.doc_id == gold.gold_doc for c in section.claims):
                m.sub_answer_hits += 1
            if section.abstained or not section.claims:
                m.false_abstentions += 1
    return m


def run_evaluation() -> list[Metrics]:
    return [
        evaluate_agent("deepdive (decompose + verifier)", ResearchAgent()),
        evaluate_agent(
            "baseline: single-query, no decomposition",
            ResearchAgent(use_decomposition=False, max_claims=3, min_coverage=0.30),
        ),
        evaluate_agent(
            "baseline: decomposition, no verifier",
            ResearchAgent(use_verifier=False),
        ),
    ]


def format_table(results: list[Metrics]) -> str:
    header = (
        "| System | Sub-q recall@3 | Sub-answer coverage | Citation coverage "
        "| Citation precision (gold) | Unsupported claims | Abstention correct "
        "| False abstention | Latency ms/question |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for m in results:
        lines.append(
            f"| {m.name} | {m.recall_at_3:.1f}% ({m.recall_at_3_hits}/{m.answerable_subqs}) "
            f"| {m.sub_answer_coverage:.1f}% ({m.sub_answer_hits}/{m.answerable_subqs}) "
            f"| {m.citation_coverage:.1f}% ({m.cited_claims}/{m.claims}) "
            f"| {m.citation_precision:.1f}% ({m.precise_claims}/{m.claims}) "
            f"| {m.unsupported_claims} | {m.abstention_correctness:.1f}% "
            f"({m.abstention_correct}/{m.unanswerable_subqs}) "
            f"| {m.false_abstention_rate:.1f}% ({m.false_abstentions}/{m.answerable_subqs}) "
            f"| {m.latency_ms_per_question:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    results = run_evaluation()
    first = results[0]
    print(
        f"Evaluation: {first.questions} research questions, "
        f"{first.answerable_subqs} answerable + {first.unanswerable_subqs} "
        f"unanswerable gold sub-questions, synthetic corpus."
    )
    print()
    print(format_table(results))
    print()
    for m in results:
        print(f"{m.name}: {m.claims} claims emitted, {m.dropped_claims} dropped by verifier.")


if __name__ == "__main__":
    main()
