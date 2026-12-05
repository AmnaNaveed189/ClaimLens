"""Public retrieve() API used by the web app and CLI."""
from __future__ import annotations

import logging
from functools import lru_cache

from config import MIN_SIMILARITY, TOP_K
from preprocess import prepare_claim
from retrieval.corpus import load_articles
from retrieval.embedder import Embedder
from retrieval.index import load_index
from retrieval.ranker import cosine_scores, top_k_indices

logger = logging.getLogger("claimlens.retrieval")


@lru_cache(maxsize=1)
def _load_stack() -> tuple:
    articles = load_articles()
    by_id = {a["article_id"]: a for a in articles}
    embeddings, article_ids, meta = load_index()
    missing = [aid for aid in article_ids if aid not in by_id]
    if missing:
        logger.warning("Index IDs not in corpus (showing first 5): %s", missing[:5])
    embedder = Embedder(model_name=meta.get("model_name"))
    return articles, by_id, embeddings, article_ids, meta, embedder


def retrieve(
    claim: str,
    top_k: int = TOP_K,
    min_similarity: float = MIN_SIMILARITY,
) -> dict:
    prepared = prepare_claim(claim)
    original = prepared["original"]
    if len(original) < 8:
        return {
            "ok": False,
            "error": "empty",
            "prepared": prepared,
            "results": [],
            "model_name": None,
        }

    articles, by_id, embeddings, article_ids, meta, embedder = _load_stack()
    query_vec = embedder.encode_queries([prepared["retrieval_text"]])[0]
    scores = cosine_scores(query_vec, embeddings)
    ranked = top_k_indices(scores, top_k, min_similarity)

    results = []
    for idx, score in ranked:
        aid = article_ids[idx]
        article = by_id.get(aid)
        if not article:
            continue
        results.append(
            {
                "article_id": aid,
                "title": article.get("title") or "",
                "source": article.get("source") or "",
                "language": article.get("language") or "",
                "url": article.get("url") or "",
                "date": article.get("date") or "",
                "topic": article.get("topic") or "",
                "similarity": round(float(score), 4),
                "text_cleaned": article.get("text_cleaned") or "",
                "claim_idea": article.get("claim_idea") or "",
            }
        )

    return {
        "ok": True,
        "error": None if results else "no_results",
        "prepared": prepared,
        "results": results,
        "model_name": meta.get("model_name"),
        "corpus_size": len(articles),
    }
