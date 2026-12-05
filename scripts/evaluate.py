"""Run Recall@K / MRR smoke tests from data/queries.jsonl."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.evaluation import run_evaluation  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps({k: v for k, v in report.items() if k != "per_query"}, indent=2))
    print("--- per query ---")
    for row in report["per_query"]:
        print(
            f"{row['id']} lang={row['lang']} R@1={row['recall_at_1']} "
            f"R@k={row['recall_at_k']} rr={row['rr']:.3f} ranked={row['ranked_ids'][:3]}"
        )
