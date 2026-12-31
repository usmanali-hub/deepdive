# deepdive

Research agent with citations on every claim: decompose a multi-part question, retrieve per sub-question, verify every citation against its source sentence, and abstain explicitly where evidence is weak. Python standard library only.

## How it works

1. **Decompose** (`deepdive/decompose.py`) — rule-based splitting of multi-part questions: `What X and how Y?`, semicolon parts, `Compare X and Y`, and comma lists after a shared prefix. No LLM call; the shapes it cannot split are named under Failure modes.
2. **Retrieve** (`deepdive/bm25.py`) — hand-written Okapi BM25 (k1=1.5, b=0.75) per sub-question over a 44-document synthetic corpus (40 topic documents across solar, batteries, urban trees and ocean energy, plus 4 planted keyword-rich distractor documents with no checkable figures). Title terms are weighted ×3.
3. **Claim** (`deepdive/research.py`) — extractive claim selection: the best-matching source sentence becomes the claim, cited as `[doc_id]`. The synthesizer is deliberately fallible in the way real synthesizers are: when a second retrieved sentence looks relevant it merges it into the claim ("Additionally, ...") but cites only the primary source.
4. **Verify** (`deepdive/verify.py`) — every claim is checked against its cited sentence before it can enter the report: at least 80% of the claim's distinct content tokens must appear in the cited sentence, and every number in the claim must appear verbatim. A rejected merge is dropped, recorded in the report, and replaced by the single supported sentence. Unsupported claims are never silently kept.
5. **Abstain** — a sub-question whose best document covers less than 45% of its terms (or scores below threshold, or has no sentence sharing ≥2 terms) gets an explicit "Insufficient evidence" section with the reason and thresholds, instead of the least-bad match dressed up as an answer.

## Results

Labelled evaluation (`deepdive/evaldata.py`): 19 research questions, 35 answerable + 4 unanswerable gold sub-questions, each with a gold document. The set deliberately includes a three-part cross-topic question, one implicit multi-part question the decomposer cannot split, one paraphrase question with weak vocabulary overlap, and four questions mixing an answerable part with an unanswerable part. Baselines run the same questions over the same corpus: **single-query** (no decomposition, one retrieval for the whole question, up to 3 claims, verifier on, coverage gate loosened to 0.30 so it does not abstain on whole questions — a strawman avoided) and **no-verifier** (decomposition on, verifier off, so under-cited merged claims are emitted as-is).

| System | Sub-q recall@3 | Sub-answer coverage | Citation coverage | Citation precision (gold) | Unsupported claims | Abstention correct | False abstention | Latency ms/question |
|---|---|---|---|---|---|---|---|---|
| **deepdive (decompose + verifier)** | 100.0% (35/35) | 94.3% (33/35) | 100.0% (34/34) | **97.1% (33/34)** | **0** | **100.0% (4/4)** | 0.0% (0/35) | ~1.5 |
| baseline: single-query, no decomposition | 100.0% (35/35) | 100.0% (35/35) | 100.0% (57/57) | 61.4% (35/57) | 0 | 0.0% (0/4) | 0.0% (0/35) | ~1.3 |
| baseline: decomposition, no verifier | 100.0% (35/35) | 94.3% (33/35) | 100.0% (34/34) | 14.7% (5/34) | 29 | 100.0% (4/4) | 0.0% (0/35) | ~1.2 |

The verifier dropped 29 under-cited merged claims across the 19 questions and fell back to the supported sentence each time. Latency is mean ms/question over 10 repeats of the eval set; across repeated runs on one machine under varying load it ranged roughly 0.7–4.4 ms/question for all three systems, so treat the table values as order-of-magnitude (a few ms), not a benchmark claim.

Reading the numbers honestly:

- **Recall@3 saturates for everyone.** At 44 documents, the top-3 for a whole two-part question usually contains both gold documents, so decomposition does **not** win on recall or sub-answer coverage here — single-query coverage is 100% because it emits 57 claims to deepdive's 34. What decomposition buys on this set is precision (97.1% vs 61.4%: fewer off-target claims) and a per-part section that can abstain (4/4 vs 0/4: single-query has nowhere to say "this part is unanswerable" without refusing the whole question).
- **The verifier is the load-bearing piece.** Without it, 29 of 34 emitted claims are under-cited merges whose citation does not support the full claim, and gold citation precision collapses to 14.7%. With it, unsupported claims are 0 and precision is 97.1%. The merge failure is modelled rule-based (see Failure modes), so this measures the guardrail mechanism, not how often a real LLM synthesizer under-cites.
- **Citation coverage is 100% by construction** in all three systems — claims are only ever created with a citation attached. It is reported because the metric was asked for, but it discriminates nothing here; precision and unsupported-claim count are the discriminating citation metrics.
- **The two sub-answer misses are the designed hard cases.** The implicit multi-part question ("temperature and air quality") is not split, so one claim covers two gold parts (33/35). The paraphrase part ("keep pavements cooler in summer") retrieves the wrong document (young-tree watering, TRE-09) and emits its claim — that is also the single imprecise citation (33/34). That is the lexical-retrieval ceiling showing, and unlike the abstention cases the system does not know it is wrong there.
- **The distractor documents never won claim selection** in this evaluation, though they appear in some top-3 lists. They are a weaker test than intended; the verifier contrast above comes from merged claims, not from distractors.
- The corpus and gold labels were authored alongside the system, thresholds (45% coverage, 80% support) are tuned on this fixture, and 97.1% here means the pipeline is wired correctly — **not** that citation precision on real research questions will be 97.1%.

Reproduce: `python3 -m deepdive.evaluate`

## Failure modes

- **Synthetic corpus.** All 44 documents were author-written for this project and the figures in them are plausible but invented; the demo report labels them as such on its face. Gold labels are exact because the fixture is authored, and the evaluation cannot measure performance on messy real sources, contradictory sources, or sources that are simply wrong.
- **Extractive, not generative.** Claims are verbatim source sentences. There is no real synthesis, so multi-source answers, comparisons and "why" questions get the nearest sentence per sub-question, not a composed answer. The one synthesis behaviour present — merging a second sentence under a single citation — is a rule-based model of a synthesizer failure mode, included so the verifier has something real to catch; it is not evidence about LLM citation behaviour.
- **Lexical retrieval misses paraphrase.** BM25 matches words, not meaning: "keep pavements cooler" shares too little vocabulary with the cooling document and retrieves the wrong one. There are no embeddings; a production version would add dense retrieval behind the same decomposition/citation interface.
- **Decomposition rule limits.** Implicit multi-part questions ("temperature and air quality"), pronoun references across parts ("...and how much does it cost?"), and nested clauses are not split or resolved. An unsplit part silently gets one claim for two questions.
- **Verifier is lexical, not entailment.** Token-support checking catches under-cited merges, copied figures from the wrong source, and invented terms. It cannot catch a claim that reuses the source's words to say the opposite ("does not reduce" vs "does reduce" shares almost every token), and the 80% threshold will pass a claim with up to 20% unsupported vocabulary.
- **One claim per sub-question.** Legitimate multi-source synthesis with a citation per sentence is not supported; the verifier's fallback is always the single best sentence, so corroborating or conflicting sources are never shown side by side.
- **Abstention trade-off.** Term coverage is a blunt instrument: a sub-question can cover well and still ask for an absent attribute (it will be answered from the nearest sentence), and a good paraphrase can be refused. Thresholds are exposed as parameters for that reason.
- **Sentence splitting is naive.** Decimals are protected (`2.8` stays one figure), but abbreviations like `e.g.` split wrongly; the corpus avoids them.
- **Scale.** BM25 search is a linear scan over document term counters. Fine at 44 documents, workable to a few thousand, and in need of posting lists well before 100k.

## Design decisions

- **Standard library only.** Hand-written BM25, rule-based decomposition, lexical verification; no dependencies to install or audit. The cost is the paraphrase and decomposition limits above.
- **One tokenizer everywhere.** Retrieval, claim selection and verification share tokenization and stemming, so "supported" means the same token view the retriever used; a verifier with a different vocabulary would disagree with retrieval for spurious reasons.
- **Numbers get an exact-match rule.** Figures are where synthesized claims drift first, so a number absent from the cited sentence fails verification outright instead of hiding inside the 80% support ratio. A planted wrong-number claim is in the test suite.
- **Drop and fall back, never silently keep.** A rejected claim is recorded in the report with its support ratio and reason, and replaced by the supported sentence. The reader can see what the verifier removed; the no-verifier baseline exists to count what would otherwise ship.
- **Abstention as a first-class output.** For research reports a confident claim on the wrong part is worse than an explicit "insufficient evidence" with thresholds shown, so weak evidence produces a refusal section, not a hedge.
- **Strong baseline over strawman.** The single-query baseline's coverage gate is loosened (0.30 vs 0.45) because the per-sub-question gate applied to whole multi-part questions makes it abstain on entire questions. Beating the stronger baseline on precision/abstention while losing to it on raw coverage is the honest shape of the result.
- **Hard cases in the labelled set.** A benchmark where every question shares vocabulary with its answer and splits cleanly measures tokenization, not research. The implicit multi-part and paraphrase questions are expected misses, kept in so the headline number stays honest.

## How to run

Requires Python 3.10+. No dependencies to install.

```bash
# Cited report for a multi-part question (default question if omitted)
python3 -m deepdive "What efficiency do monocrystalline solar panels achieve and how much does rooftop solar cost per watt and how are fusion reactors licensed for commercial power plants?"

# Same question with the verifier off, to see under-cited merges emitted
python3 -m deepdive --no-verifier

# Labelled evaluation vs both baselines
python3 -m deepdive.evaluate
# or: python3 -m deepdive --eval

# End-to-end demo: report + no-verifier contrast + metrics
python3 examples/demo.py

# Tests (60)
python3 -m unittest discover -s tests
```

As a library:

```python
from deepdive import ResearchAgent

report = ResearchAgent().research(
    "How many cycles does LFP chemistry survive and how fast do batteries self-discharge each month?"
)
print(report.render())          # cited report, abstentions explicit
print([c.doc_id for c in report.claims])
print(len(report.dropped_claims))  # under-cited merges the verifier removed
```
