"""Variant evaluation on dev/test. Saves JSON to data/ and prints a summary."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.variant_evaluation import run_variant_evaluation  # noqa: E402

logging.basicConfig(level=logging.WARNING)


def hit_at_k(row: dict) -> float:
    return 1.0 if set(row["ranked_ids"]) & set(row["correct_ids"]) else 0.0


def hit_at_1(row: dict) -> float:
    return 1.0 if row["ranked_ids"][:1] and row["ranked_ids"][0] in row["correct_ids"] else 0.0


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    r = run_variant_evaluation(k=5, fusion_strategy="max", split_filter=split)

    pv = r["per_variant"]
    r["overall"]["hit_at_1"] = round(sum(map(hit_at_1, pv)) / len(pv), 4)
    r["overall"]["hit_at_5"] = round(sum(map(hit_at_k, pv)) / len(pv), 4)

    # Threshold calibration: top-1 score when right vs wrong
    right = [v["top_hit_sim"] for v in pv if hit_at_1(v) and v["top_hit_sim"]]
    wrong = [v["top_hit_sim"] for v in pv if not hit_at_1(v) and v["top_hit_sim"]]
    avg = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    r["calibration"] = {
        "top1_sim_mean_when_correct": avg(right),
        "top1_sim_mean_when_wrong": avg(wrong),
        "n_correct": len(right),
        "n_wrong": len(wrong),
    }

    out = ROOT / "data" / f"eval_{split}.json"
    out.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== split: {split} ===")
    print("overall      :", r["overall"])
    print("fused/group  :", r["fused_overall"])
    print("by_language  :")
    for lang, m in r["by_language"].items():
        print("  ", lang, m)
    print("calibration  :", r["calibration"])
    print("saved ->", out)