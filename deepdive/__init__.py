"""deepdive: research agent with citations on every claim.

Decompose a multi-part question, retrieve per sub-question with BM25,
synthesize claims, verify every citation against its source sentence,
and abstain explicitly where evidence is weak. Standard library only.
"""
from .bm25 import BM25Index, ScoredDoc
from .corpus import CORPUS, Document
from .decompose import decompose
from .research import Report, ResearchAgent, Section
from .verify import Claim, Verdict, verify_claim

__all__ = [
    "BM25Index",
    "CORPUS",
    "Claim",
    "Document",
    "Report",
    "ResearchAgent",
    "ScoredDoc",
    "Section",
    "Verdict",
    "decompose",
    "verify_claim",
]
