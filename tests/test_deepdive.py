import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepdive import BM25Index, CORPUS, Claim, ResearchAgent, decompose, verify_claim
from deepdive.corpus import BY_ID, Document
from deepdive.evaldata import EVAL_SET
from deepdive.evaluate import evaluate_agent, run_evaluation
from deepdive.tokenize import (
    content_token_set,
    content_tokens,
    numbers,
    split_sentences,
    tokenize,
)


class TestTokenize(unittest.TestCase):
    def test_lowercases(self):
        self.assertEqual(tokenize("Solar PANELS"), ["solar", "panel"])

    def test_plural_stem(self):
        self.assertIn("tree", tokenize("trees"))

    def test_ss_not_stemmed(self):
        self.assertIn("glass", tokenize("glass"))

    def test_status_not_stemmed(self):
        self.assertIn("status", tokenize("status"))

    def test_stopwords_removed_from_content(self):
        self.assertNotIn("the", content_tokens("the panel and the roof"))

    def test_numbers_extracted(self):
        self.assertEqual(numbers("about 2.8 dollars and 22 percent"), ["2.8", "22"])

    def test_sentence_split_basic(self):
        self.assertEqual(len(split_sentences("One fact. Another fact.")), 2)

    def test_sentence_split_protects_decimals(self):
        parts = split_sentences("It costs 2.8 dollars per watt. Panels degrade 0.5 percent yearly.")
        self.assertEqual(len(parts), 2)
        self.assertIn("2.8", parts[0])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(CORPUS)

    def test_empty_corpus_rejected(self):
        with self.assertRaises(ValueError):
            BM25Index([])

    def test_exact_topic_ranks_first(self):
        top = self.index.search("monocrystalline panel efficiency", k=3)
        self.assertEqual(top[0].doc.id, "SOL-01")

    def test_scores_positive_and_sorted(self):
        results = self.index.search("battery lithium cycles", k=5)
        scores = [r.score for r in results]
        self.assertTrue(all(s > 0 for s in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_no_match_returns_empty(self):
        self.assertEqual(self.index.search("quantum teleportation photons"), [])

    def test_k_limits_results(self):
        self.assertLessEqual(len(self.index.search("solar panel", k=2)), 2)

    def test_k_zero_returns_empty(self):
        self.assertEqual(self.index.search("solar panel", k=0), [])

    def test_deterministic_tie_break(self):
        a = [r.doc.id for r in self.index.search("solar", k=5)]
        b = [r.doc.id for r in self.index.search("solar", k=5)]
        self.assertEqual(a, b)

    def test_title_weighting(self):
        docs = [
            Document("A", "Zebra handling", "t", "Some general text about animals and care."),
            Document("B", "General notes", "t", "A zebra appears once in this longer general text about many other animals and topics and care routines."),
        ]
        top = BM25Index(docs).search("zebra", k=2)
        self.assertEqual(top[0].doc.id, "A")

    def test_idf_rare_term_higher(self):
        self.assertGreater(self.index.idf("perovskite"), self.index.idf("solar"))


class TestDecompose(unittest.TestCase):
    def test_empty_question(self):
        self.assertEqual(decompose("   "), [])

    def test_single_question_unchanged(self):
        self.assertEqual(decompose("What is a tidal barrage?"), ["What is a tidal barrage?"])

    def test_and_how_split(self):
        parts = decompose("What efficiency do panels achieve and how much do they cost?")
        self.assertEqual(len(parts), 2)

    def test_and_what_split(self):
        parts = decompose("How does storage work and what causes thermal runaway?")
        self.assertEqual(len(parts), 2)
        self.assertTrue(parts[1].startswith("What"))

    def test_semicolon_split(self):
        parts = decompose("What is X in batteries; what stops dendrites and what is canopy cover?")
        self.assertEqual(len(parts), 3)

    def test_compare_split(self):
        parts = decompose("Compare solar panels and tidal turbines")
        self.assertEqual(len(parts), 2)

    def test_list_split(self):
        parts = decompose("What are solar panels, batteries and urban trees?")
        self.assertEqual(len(parts), 3)

    def test_implicit_multipart_not_split(self):
        # Named limit: noun-phrase conjunction is not a sub-question split.
        parts = decompose("How do urban trees affect street temperature and air quality?")
        self.assertEqual(len(parts), 1)

    def test_parts_end_with_question_mark(self):
        for part in decompose("What is X and how does Y work"):
            self.assertTrue(part.endswith("?"))

    def test_three_part_question(self):
        q = ("What efficiency do perovskite cells reach; what stops dendrites "
             "and what canopy cover target helps?")
        self.assertEqual(len(decompose(q)), 3)


class TestVerify(unittest.TestCase):
    def test_verbatim_claim_supported(self):
        s = "Panels convert 22 percent of sunlight."
        self.assertTrue(verify_claim(Claim(s, "SOL-01", s)).supported)

    def test_planted_unsupported_claim_caught(self):
        claim = Claim(
            "Panels convert 22 percent of sunlight and store energy overnight in batteries.",
            "SOL-01",
            "Panels convert 22 percent of sunlight.",
        )
        verdict = verify_claim(claim)
        self.assertFalse(verdict.supported)
        self.assertIn("batterie", verdict.missing_tokens)  # stemmed form

    def test_wrong_number_caught_even_with_high_overlap(self):
        claim = Claim(
            "Monocrystalline solar panels convert about 41 percent of incoming sunlight into electricity.",
            "SOL-01",
            "Monocrystalline solar panels convert about 22 percent of incoming sunlight into electricity.",
        )
        verdict = verify_claim(claim)
        self.assertFalse(verdict.supported)
        self.assertEqual(verdict.missing_numbers, ("41",))

    def test_number_from_other_sentence_caught(self):
        claim = Claim("Rooftop solar costs 115 dollars per watt.", "SOL-02",
                      "Rooftop solar typically costs about 2.8 dollars per watt installed.")
        self.assertFalse(verify_claim(claim).supported)

    def test_empty_claim_never_supported(self):
        self.assertFalse(verify_claim(Claim("The and of", "X", "anything")).supported)

    def test_support_ratio_reported(self):
        verdict = verify_claim(Claim("solar panels batteries trees ocean", "X", "solar panels"))
        self.assertAlmostEqual(verdict.support_ratio, 0.4)

    def test_min_support_threshold_respected(self):
        claim = Claim("solar panels batteries", "X", "solar panels")
        self.assertTrue(verify_claim(claim, min_support=0.5).supported)
        self.assertFalse(verify_claim(claim, min_support=0.9).supported)

    def test_citation_format(self):
        self.assertEqual(Claim("text.", "SOL-01", "text.").citation(), "[SOL-01]")

    def test_render_appends_citation(self):
        self.assertTrue(Claim("A fact.", "BAT-03", "A fact.").render().endswith("[BAT-03]"))

    def test_merged_claim_under_cited(self):
        s1 = "Panels convert sunlight into electricity."
        claim = Claim(s1 + " Additionally, batteries store charge for the evening peak.",
                      "SOL-01", s1)
        self.assertFalse(verify_claim(claim).supported)


class TestResearch(unittest.TestCase):
    def setUp(self):
        self.agent = ResearchAgent()

    def test_report_has_section_per_subquestion(self):
        report = self.agent.research(
            "What efficiency do monocrystalline panels achieve and how much does rooftop solar cost per watt?")
        self.assertEqual(len(report.sections), 2)

    def test_every_claim_cited(self):
        report = self.agent.research(
            "What efficiency do monocrystalline panels achieve and how much does rooftop solar cost per watt?")
        self.assertTrue(report.claims)
        for claim in report.claims:
            self.assertIn(f"[{claim.doc_id}]", claim.render())

    def test_every_emitted_claim_verifies(self):
        for q in EVAL_SET:
            for claim in self.agent.research(q.question).claims:
                self.assertTrue(verify_claim(claim).supported, claim)

    def test_unanswerable_subquestion_abstains(self):
        report = self.agent.research(
            "How are fusion reactors licensed for commercial power plants?")
        self.assertTrue(report.sections[0].abstained)
        self.assertEqual(report.claims, [])

    def test_mixed_question_answers_one_abstains_other(self):
        report = self.agent.research(
            "What efficiency do monocrystalline solar panels achieve and how are "
            "fusion reactors licensed for commercial power plants?")
        self.assertFalse(report.sections[0].abstained)
        self.assertTrue(report.sections[1].abstained)

    def test_abstention_rendered_explicitly(self):
        text = self.agent.research(
            "How do quantum teleportation relays transmit entangled photons?").render()
        self.assertIn("Insufficient evidence", text)

    def test_verifier_drops_merged_claims(self):
        report = self.agent.research(
            "What efficiency do monocrystalline solar panels achieve and how much "
            "does rooftop solar cost per watt?")
        self.assertGreaterEqual(len(report.dropped_claims), 1)
        for claim, verdict in report.dropped_claims:
            self.assertFalse(verdict.supported)

    def test_no_verifier_emits_unsupported(self):
        agent = ResearchAgent(use_verifier=False)
        unsupported = [
            c for q in EVAL_SET for c in agent.research(q.question).claims
            if not verify_claim(c).supported
        ]
        self.assertGreater(len(unsupported), 0)

    def test_claim_cites_gold_doc_for_clear_question(self):
        report = self.agent.research("How many cycles does LFP chemistry survive?")
        self.assertEqual(report.claims[0].doc_id, "BAT-03")

    def test_distractor_not_cited_for_clear_question(self):
        report = self.agent.research(
            "What efficiency do monocrystalline solar panels achieve?")
        self.assertNotIn(report.claims[0].doc_id, {"DIS-01", "DIS-02", "DIS-03", "DIS-04"})

    def test_empty_question_no_sections(self):
        self.assertEqual(self.agent.research("").sections, [])

    def test_render_labels_synthetic_corpus(self):
        text = self.agent.research("What is a tidal barrage?").render()
        self.assertIn("synthetic", text.lower())

    def test_single_query_baseline_one_section(self):
        agent = ResearchAgent(use_decomposition=False, max_claims=3, min_coverage=0.30)
        report = agent.research(
            "What efficiency do monocrystalline panels achieve and how much does rooftop solar cost per watt?")
        self.assertEqual(len(report.sections), 1)
        self.assertGreater(len(report.claims), 1)


class TestCorpusAndEval(unittest.TestCase):
    def test_corpus_size(self):
        self.assertEqual(len(CORPUS), 44)

    def test_doc_ids_unique(self):
        self.assertEqual(len({d.id for d in CORPUS}), len(CORPUS))

    def test_four_topics_present(self):
        topics = {d.topic for d in CORPUS}
        self.assertTrue({"solar", "batteries", "trees", "ocean"} <= topics)

    def test_distractors_present(self):
        self.assertEqual(sum(1 for d in CORPUS if d.topic == "distractor"), 4)

    def test_eval_gold_docs_exist(self):
        for q in EVAL_SET:
            for sub in q.sub_questions:
                if sub.gold_doc is not None:
                    self.assertIn(sub.gold_doc, BY_ID)

    def test_eval_has_unanswerable(self):
        self.assertEqual(
            sum(1 for q in EVAL_SET for s in q.sub_questions if s.gold_doc is None), 4)

    def test_system_beats_no_verifier_on_precision(self):
        system, _single, no_verifier = run_evaluation()
        self.assertGreater(system.citation_precision, no_verifier.citation_precision)
        self.assertEqual(system.unsupported_claims, 0)
        self.assertGreater(no_verifier.unsupported_claims, 0)

    def test_system_abstains_on_all_unanswerable(self):
        system = evaluate_agent("system", ResearchAgent())
        self.assertEqual(system.abstention_correct, system.unanswerable_subqs)

    def test_system_precision_above_single_query(self):
        system, single, _ = run_evaluation()
        self.assertGreater(system.citation_precision, single.citation_precision)
        self.assertLess(system.claims, single.claims)

    def test_content_tokens_of_claim_subset_of_cited(self):
        # Invariant behind citation precision: emitted claim tokens come
        # from the cited sentence (support ratio 1.0 for verbatim claims).
        agent = ResearchAgent()
        for q in EVAL_SET:
            for claim in agent.research(q.question).claims:
                self.assertTrue(
                    content_token_set(claim.text) <= content_token_set(claim.cited_sentence))


if __name__ == "__main__":
    unittest.main()
