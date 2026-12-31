"""End-to-end demo: a cited report, the no-verifier contrast, and metrics.

Run from the repository root:  python3 examples/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from deepdive import ResearchAgent  # noqa: E402
from deepdive.evaluate import format_table, run_evaluation  # noqa: E402

QUESTION = (
    "What efficiency do monocrystalline solar panels achieve and how much "
    "does rooftop solar cost per watt and how are fusion reactors licensed "
    "for commercial power plants?"
)


def main() -> None:
    print("=== deepdive report (decomposition + citation verifier) ===")
    print()
    print(ResearchAgent().research(QUESTION).render())

    print("=== Same question, verifier off (under-cited merges emitted) ===")
    print()
    print(ResearchAgent(use_verifier=False).research(QUESTION).render())

    print("=== Labelled evaluation vs baselines ===")
    print()
    print(format_table(run_evaluation()))


if __name__ == "__main__":
    main()
