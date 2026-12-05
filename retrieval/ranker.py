"""Cosine-similarity ranking. Scores are semantic similarity, not truth."""
from __future__ import annotations

import numpy as np


def cosine_scores(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    q = query_vec.reshape(1, -1).astype(np.float32)
    docs = doc_matrix.astype(np.float32)
    # Vectors are L2-normalized at encode time; still guard empty rows.
    q_norm = np.linalg.norm(q, axis=1, keepdims=True)
    d_norm = np.linalg.norm(docs, axis=1, keepdims=True)
    q = q / np.clip(q_norm, 1e-9, None)
    docs = docs / np.clip(d_norm, 1e-9, None)
    return (docs @ q.T).ravel()


def top_k_indices(scores: np.ndarray, k: int, min_score: float) -> list[tuple[int, float]]:
    if scores.size == 0:
        return []
    k = max(1, min(k, scores.size))
    # argpartition then sort the shortlist
    if k < scores.size:
        pool = np.argpartition(-scores, k)[:k]
    else:
        pool = np.arange(scores.size)
    ranked = sorted(pool.tolist(), key=lambda i: float(scores[i]), reverse=True)
    out = []
    for idx in ranked:
        score = float(scores[idx])
        if score < min_score:
            continue
        out.append((idx, score))
    return out
