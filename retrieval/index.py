"""Build and load NumPy embedding index aligned with article IDs."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from config import EMBEDDINGS_PATH, INDEX_META_PATH, MAX_PASSAGE_CHARS
from retrieval.corpus import load_articles, passage_text
from retrieval.embedder import Embedder

logger = logging.getLogger("claimlens.index")


def build_index(
    embedder: Embedder | None = None,
    embeddings_path: Path | None = None,
    meta_path: Path | None = None,
) -> dict:
    articles = load_articles()
    embedder = embedder or Embedder()
    passages = [passage_text(a, MAX_PASSAGE_CHARS) for a in articles]
    logger.info("Encoding %s passages with %s", len(passages), embedder.model_name)
    matrix = embedder.encode_passages(passages)
    ids = np.array([a["article_id"] for a in articles], dtype=object)

    out = embeddings_path or EMBEDDINGS_PATH
    meta_out = meta_path or INDEX_META_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, embeddings=matrix, article_ids=ids)

    meta = {
        "model_name": embedder.model_name,
        "uses_e5_prefix": embedder.uses_e5_prefix,
        "article_count": int(len(articles)),
        "embedding_dim": int(matrix.shape[1]),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "source": "data/articles_clean.jsonl",
        "note": "Vectors are semantic embeddings, not truth labels.",
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote %s and %s", out, meta_out)
    return meta


def load_index(
    embeddings_path: Path | None = None,
    meta_path: Path | None = None,
) -> tuple[np.ndarray, list[str], dict]:
    path = embeddings_path or EMBEDDINGS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Embedding index missing at {path}. Run: python scripts/build_index.py"
        )
    payload = np.load(path, allow_pickle=True)
    embeddings = payload["embeddings"].astype(np.float32)
    article_ids = [str(x) for x in payload["article_ids"].tolist()]
    meta_file = meta_path or INDEX_META_PATH
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    if embeddings.shape[0] != len(article_ids):
        raise RuntimeError("embeddings.npz is misaligned with article_ids")
    return embeddings, article_ids, meta
