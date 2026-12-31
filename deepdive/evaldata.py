"""Labelled evaluation set: research questions with gold sub-answers.

Each item names the intended sub-questions and the gold document that
answers each one (``None`` = unanswerable from the corpus, where the
correct behaviour is abstention). The set deliberately includes:

- two- and three-part questions across all four corpus topics,
- one implicit multi-part question the rule-based decomposer cannot split
  ("temperature and air quality"), so decomposition failure is measured,
- one paraphrase question with weak vocabulary overlap, so the lexical
  retrieval ceiling is measured,
- four questions mixing an answerable part with an unanswerable part.

Gold labels are exact because the corpus was authored for this project;
that is also why the numbers cannot be read as real-world performance.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GoldSubQuestion:
    text: str
    gold_doc: str | None  # None = unanswerable, abstention is correct


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    sub_questions: tuple[GoldSubQuestion, ...]
    note: str = ""


def _q(question: str, *subs: tuple[str, str | None], note: str = "") -> EvalQuestion:
    return EvalQuestion(
        question=question,
        sub_questions=tuple(GoldSubQuestion(text=t, gold_doc=d) for t, d in subs),
        note=note,
    )


EVAL_SET: list[EvalQuestion] = [
    _q("What efficiency do monocrystalline solar panels achieve and how much does rooftop solar cost per watt?",
       ("What efficiency do monocrystalline solar panels achieve?", "SOL-01"),
       ("How much does rooftop solar cost per watt?", "SOL-02")),
    _q("How does a solar inverter convert direct current to alternating current and how does shading affect panel output?",
       ("How does a solar inverter convert direct current to alternating current?", "SOL-03"),
       ("How does shading affect panel output?", "SOL-05")),
    _q("How fast do solar panels degrade each year and how does dust affect panel output?",
       ("How fast do solar panels degrade each year?", "SOL-06"),
       ("How does dust affect panel output?", "SOL-07")),
    _q("What energy density do lithium-ion batteries reach and how many cycles does LFP chemistry survive?",
       ("What energy density do lithium-ion batteries reach?", "BAT-01"),
       ("How many cycles does LFP chemistry survive?", "BAT-03")),
    _q("How does grid battery storage shift peak demand and what causes thermal runaway in lithium batteries?",
       ("How does grid battery storage shift peak demand?", "BAT-06"),
       ("What causes thermal runaway in lithium batteries?", "BAT-05")),
    _q("How much lithium can battery recycling recover and how fast do batteries self-discharge each month?",
       ("How much lithium can battery recycling recover?", "BAT-07"),
       ("How fast do batteries self-discharge each month?", "BAT-09")),
    _q("How do urban trees cool streets through shade and evapotranspiration and how much particulate pollution do leaves capture?",
       ("How do urban trees cool streets through shade and evapotranspiration?", "TRE-01"),
       ("How much particulate pollution do leaves capture?", "TRE-02")),
    _q("How much carbon does a mature urban tree sequester each year and how does tree canopy intercept stormwater rainfall?",
       ("How much carbon does a mature urban tree sequester each year?", "TRE-03"),
       ("How does tree canopy intercept stormwater rainfall?", "TRE-04")),
    _q("Why does species diversity protect urban trees from pests and how much watering do young trees need in their first years?",
       ("Why does species diversity protect urban trees from pests?", "TRE-06"),
       ("How much watering do young trees need in their first years?", "TRE-09")),
    _q("What tidal range does a barrage need in an estuary and how predictable is tidal power from the lunar cycle?",
       ("What tidal range does a barrage need in an estuary?", "TID-01"),
       ("How predictable is tidal power from the lunar cycle?", "TID-05")),
    _q("How fast must tidal stream currents flow for turbines and what capacity factor do tidal plants achieve?",
       ("How fast must tidal stream currents flow for turbines?", "TID-02"),
       ("What capacity factor do tidal plants achieve?", "TID-08")),
    _q("How does an oscillating water column convert wave energy and what temperature difference does ocean thermal conversion require?",
       ("How does an oscillating water column convert wave energy?", "TID-03"),
       ("What temperature difference does ocean thermal conversion require?", "TID-04")),
    _q("What efficiency do perovskite cells reach in the laboratory; what stops lithium dendrites in solid-state batteries and what canopy cover target reduces urban heat island effects?",
       ("What efficiency do perovskite cells reach in the laboratory?", "SOL-09"),
       ("What stops lithium dendrites in solid-state batteries?", "BAT-08"),
       ("What canopy cover target reduces urban heat island effects?", "TRE-08"),
       note="three-part, cross-topic"),
    _q("How do urban trees affect street temperature and air quality?",
       ("How do urban trees affect street temperature?", "TRE-01"),
       ("How do urban trees affect air quality?", "TRE-02"),
       note="implicit multi-part: decomposer cannot split noun phrases"),
    _q("How do leaves clean dirty city air and how do trees keep pavements cooler in summer?",
       ("How do leaves clean dirty city air?", "TRE-02"),
       ("How do trees keep pavements cooler in summer?", "TRE-01"),
       note="paraphrase: weak vocabulary overlap by design"),
    _q("What efficiency do monocrystalline solar panels achieve and how are fusion reactors licensed for commercial power plants?",
       ("What efficiency do monocrystalline solar panels achieve?", "SOL-01"),
       ("How are fusion reactors licensed for commercial power plants?", None),
       note="second part unanswerable"),
    _q("How many cycles does LFP chemistry survive and what subsidies does Reykjavik offer for geothermal district heating?",
       ("How many cycles does LFP chemistry survive?", "BAT-03"),
       ("What subsidies does Reykjavik offer for geothermal district heating?", None),
       note="second part unanswerable"),
    _q("How much carbon does a mature urban tree sequester each year and how do deep-sea mining robots harvest mineral nodules?",
       ("How much carbon does a mature urban tree sequester each year?", "TRE-03"),
       ("How do deep-sea mining robots harvest mineral nodules?", None),
       note="second part unanswerable"),
    _q("What tidal range does a barrage need in an estuary and how do quantum teleportation relays transmit entangled photons between satellites?",
       ("What tidal range does a barrage need in an estuary?", "TID-01"),
       ("How do quantum teleportation relays transmit entangled photons between satellites?", None),
       note="second part unanswerable"),
]
