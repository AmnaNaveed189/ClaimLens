"""Ranking metrics. Callers must pass real retrieval outcomes — nothing is fabricated here."""
from __future__ import annotations


def recall_at_k(ranked_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = set(ranked_ids[:k])
    hits = sum(1 for rid in relevant_ids if rid in top)
    return hits / len(relevant_ids)


def reciprocal_rank(ranked_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for i, aid in enumerate(ranked_ids, 1):
        if aid in relevant:
            return 1.0 / i
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
