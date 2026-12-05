"""Load the cleaned 131-article corpus. Does not scrape or rewrite source files."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from config import CLEAN_JSONL

logger = logging.getLogger("claimlens.corpus")


def load_articles(path: Path | None = None) -> list[dict]:
    source = path or CLEAN_JSONL
    if not source.exists():
        raise FileNotFoundError(f"Cleaned corpus not found: {source}")

    articles = []
    with source.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipped invalid JSONL on line %s", line_no)
                continue
            if not rec.get("article_id"):
                continue
            articles.append(rec)

    if not articles:
        raise RuntimeError(f"No articles loaded from {source}")
    logger.info("Loaded %s cleaned articles from %s", len(articles), source)
    return articles


def passage_text(article: dict, max_chars: int) -> str:
    title = (article.get("title") or "").strip()
    claim_idea = (article.get("claim_idea") or "").strip()
    body = (article.get("text_cleaned") or "").strip()
    parts = [p for p in (title, claim_idea, body) if p]
    text = "\n".join(parts)
    if len(text) > max_chars:
        text = text[:max_chars]
    return text
