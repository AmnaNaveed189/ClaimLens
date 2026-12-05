"""Smoke evaluation against paraphrases of existing claim_ideas. No synthetic scores."""
from __future__ import annotations

import json
from pathlib import Path

from config import QUERIES_PATH
from evaluation.metrics import mean, recall_at_k, reciprocal_rank
from retrieval import retrieve


def load_queries(path: Path | None = None) -> list[dict]:
    source = path or QUERIES_PATH
    rows = []
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_evaluation(k: int = 5) -> dict:
    queries = load_queries()
    per = []
    for row in queries:
        payload = retrieve(row["query"], top_k=k)
        ranked = [hit["article_id"] for hit in payload.get("results") or []]
        relevant = row.get("relevant_ids") or []
        per.append(
            {
                "id": row.get("id"),
                "lang": row.get("lang"),
                "origin": row.get("origin"),
                "ranked_ids": ranked,
                "recall_at_1": recall_at_k(ranked, relevant, 1),
                "recall_at_k": recall_at_k(ranked, relevant, k),
                "rr": reciprocal_rank(ranked, relevant),
            }
        )
    return {
        "n_queries": len(per),
        "k": k,
        "macro_recall_at_1": round(mean([r["recall_at_1"] for r in per]), 4),
        "macro_recall_at_k": round(mean([r["recall_at_k"] for r in per]), 4),
        "mrr": round(mean([r["rr"] for r in per]), 4),
        "note": "Computed live from the current index. Not a published benchmark.",
        "per_query": per,
    }
