"""Pretrained multilingual embeddings. No LLM fine-tuning."""
from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import (
    E5_MODELS,
    EMBED_BATCH_SIZE,
    FALLBACK_MODEL,
    MAX_QUERY_CHARS,
    PREFERRED_MODEL,
)

logger = logging.getLogger("claimlens.embedder")


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
    summed = torch.sum(last_hidden * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


class Embedder:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name or PREFERRED_MODEL
        self.uses_e5_prefix = False
        self.tokenizer = None
        self.model = None
        self._load()

    def _load(self) -> None:
        names = [self.model_name]
        if self.model_name != FALLBACK_MODEL:
            names.append(FALLBACK_MODEL)
        last_error = None
        for name in names:
            try:
                logger.info("Loading embedding model %s on %s", name, self.device)
                self.tokenizer = AutoTokenizer.from_pretrained(name)
                self.model = AutoModel.from_pretrained(name)
                self.model.to(self.device)
                self.model.eval()
                self.model_name = name
                self.uses_e5_prefix = name in E5_MODELS or "multilingual-e5" in name
                logger.info("Ready: %s (e5 prefixes=%s)", name, self.uses_e5_prefix)
                return
            except Exception as exc:  # network, disk, missing files
                last_error = exc
                logger.warning("Could not load %s: %s", name, exc)
        raise RuntimeError(f"Failed to load embedding models: {last_error}")

    def _prefixed(self, texts: list[str], kind: str) -> list[str]:
        clipped = [(t or "")[:MAX_QUERY_CHARS if kind == "query" else 8000] for t in texts]
        if not self.uses_e5_prefix:
            return clipped
        prefix = "query: " if kind == "query" else "passage: "
        return [prefix + t for t in clipped]

    @torch.inference_mode()
    def encode(self, texts: list[str], kind: str = "passage", batch_size: int | None = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        batch_size = batch_size or EMBED_BATCH_SIZE
        prepared = self._prefixed(texts, kind)
        vectors = []
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            encoded = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            output = self.model(**encoded)
            pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(vectors)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, kind="query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, kind="passage")
