"""Build data/embeddings.npz from the cleaned 131-article corpus."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.index import build_index  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


if __name__ == "__main__":
    meta = build_index()
    print("=== Index built ===")
    for key, value in meta.items():
        print(f"{key}: {value}")
    print("First-run note: Hugging Face will download the pretrained model (multilingual-e5-small, or MiniLM fallback).")
