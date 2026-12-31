"""Command line: ask a research question, or run the labelled evaluation."""
from __future__ import annotations

import argparse

from .evaluate import main as evaluate_main
from .research import ResearchAgent

DEFAULT_QUESTION = (
    "What efficiency do monocrystalline solar panels achieve and how much "
    "does rooftop solar cost per watt and how are fusion reactors licensed "
    "for commercial power plants?"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="deepdive",
        description="Research agent with citations on every claim (synthetic corpus).",
    )
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION,
                        help="multi-part research question")
    parser.add_argument("--eval", action="store_true",
                        help="run the labelled evaluation vs both baselines")
    parser.add_argument("--no-verifier", action="store_true",
                        help="emit synthesizer claims without citation verification")
    parser.add_argument("--no-decomposition", action="store_true",
                        help="single-query retrieval for the whole question")
    args = parser.parse_args(argv)
    if args.eval:
        evaluate_main()
        return 0
    agent = ResearchAgent(
        use_decomposition=not args.no_decomposition,
        use_verifier=not args.no_verifier,
        max_claims=3 if args.no_decomposition else 1,
        min_coverage=0.30 if args.no_decomposition else 0.45,
    )
    print(agent.research(args.question).render(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
