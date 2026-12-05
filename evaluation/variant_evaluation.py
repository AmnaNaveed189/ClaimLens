"""Variant-aware evaluation: Recall@K and MRR across all claim variants.

Runs retrieval for every claim variant (en, ur, roman_ur, roman_ur_alt)
and reports:

  1. Per-variant metrics  — how well each language version retrieves on its own.
  2. Per-group fused metrics — after score-fusion across all variants of a group.
  3. Per-split breakdown  — train / dev / test.
  4. Cross-variant consistency — fraction of groups where every variant retrieves
     the correct article in its top-K.
"""
from __future__ import annotations

import logging
from collections import defaultdict

from evaluation.metrics import mean, recall_at_k, reciprocal_rank
from retrieval.variant_retrieval import (
    group_variants,
    load_claim_variants,
    retrieve_claim_text,
    retrieve_variants,
)

logger = logging.getLogger("claimlens.variant_eval")


# ---------------------------------------------------------------------------
# Per-variant (single-text) evaluation
# ---------------------------------------------------------------------------

def _eval_single_variant(rec: dict, top_k: int) -> dict:
    """Retrieve for one claim text and score against its correct_article_ids."""
    text = rec.get("text", "")
    correct = rec.get("correct_article_ids") or []
    hits = retrieve_claim_text(text, top_k=top_k, min_similarity=0.0)
    ranked = [h["article_id"] for h in hits]
    return {
        "claim_id":    rec.get("claim_id"),
        "group_id":    rec.get("group_id"),
        "language":    rec.get("language"),
        "spelling_style": rec.get("spelling_style", "primary"),
        "split":       rec.get("split", ""),
        "text":        text,
        "ranked_ids":  ranked,
        "correct_ids": correct,
        "recall_at_1": recall_at_k(ranked, correct, 1),
        "recall_at_k": recall_at_k(ranked, correct, top_k),
        "rr":          reciprocal_rank(ranked, correct),
        "top_hit_id":  ranked[0] if ranked else None,
        "top_hit_sim": hits[0]["similarity"] if hits else None,
    }


# ---------------------------------------------------------------------------
# Full variant evaluation
# ---------------------------------------------------------------------------

def run_variant_evaluation(
    k: int = 5,
    fusion_strategy: str = "max",
    split_filter: str | None = None,
) -> dict:
    """Evaluate retrieval across all claim variants.

    Parameters
    ----------
    k : int
        Recall@K cutoff.
    fusion_strategy : str
        Score-fusion strategy for group-level metrics ("max", "mean", "sum").
    split_filter : str | None
        If set, only evaluate groups with this split label (e.g. "dev", "test").

    Returns
    -------
    Large dict with:
      per_variant  — one record per claim variant.
      per_group    — one record per group (fused across variants).
      by_language  — aggregated metrics per language tag.
      by_split     — aggregated metrics per split.
      overall      — macro-averaged metrics across all variants.
      fused_overall— macro-averaged group-level fused metrics.
    """
    all_claims = load_claim_variants()
    groups = group_variants(all_claims)

    # Optionally filter by split
    if split_filter:
        groups = {
            gid: recs
            for gid, recs in groups.items()
            if any(r.get("split") == split_filter for r in recs)
        }
        logger.info("Filtered to split=%r: %d groups", split_filter, len(groups))

    per_variant: list[dict] = []
    per_group:   list[dict] = []

    total_groups = len(groups)
    for i, (gid, recs) in enumerate(groups.items(), 1):
        if i % 20 == 0 or i == total_groups:
            logger.info("Evaluating group %d/%d (%s)", i, total_groups, gid)

        # --- Per-variant (independent) evaluation ---
        for rec in recs:
            row = _eval_single_variant(rec, top_k=k)
            per_variant.append(row)

        # --- Group-level fused evaluation ---
        group_result = retrieve_variants(
            recs,
            top_k=k * 2,                     # wider net per variant for fusion
            min_similarity_per_variant=0.0,
            fusion_strategy=fusion_strategy,
            final_top_k=k,
            final_min_similarity=0.0,         # apply threshold after fusion
        )
        correct = group_result.get("correct_article_ids") or []
        ranked  = group_result.get("ranked_ids") or []
        # Cross-variant consistency: did every variant independently retrieve correct?
        variant_rows = [v for v in per_variant if v["group_id"] == gid]
        all_hit = all(v["recall_at_1"] > 0 for v in variant_rows) if variant_rows else False

        per_group.append({
            "group_id":           gid,
            "split":              group_result.get("split"),
            "correct_ids":        correct,
            "ranked_ids":         ranked,
            "recall_at_1":        recall_at_k(ranked, correct, 1),
            "recall_at_k":        recall_at_k(ranked, correct, k),
            "rr":                 reciprocal_rank(ranked, correct),
            "n_variants":         len(group_result.get("variants") or []),
            "all_variants_hit_at_1": all_hit,
            "fused_results":      group_result.get("fused_results") or [],
        })

    # --- Aggregate by language ---
    by_language: dict[str, list[dict]] = defaultdict(list)
    for row in per_variant:
        lang_key = row["language"]
        if row["spelling_style"] != "primary":
            lang_key = f"{lang_key}_alt"
        by_language[lang_key].append(row)

    lang_summary = {
        lang: {
            "n":              len(rows),
            "recall_at_1":    round(mean([r["recall_at_1"] for r in rows]), 4),
            f"recall_at_{k}": round(mean([r["recall_at_k"] for r in rows]), 4),
            "mrr":            round(mean([r["rr"]          for r in rows]), 4),
        }
        for lang, rows in by_language.items()
    }

    # --- Aggregate by split ---
    by_split: dict[str, list[dict]] = defaultdict(list)
    for row in per_variant:
        by_split[row["split"] or "unknown"].append(row)

    split_summary = {
        sp: {
            "n":              len(rows),
            "recall_at_1":    round(mean([r["recall_at_1"] for r in rows]), 4),
            f"recall_at_{k}": round(mean([r["recall_at_k"] for r in rows]), 4),
            "mrr":            round(mean([r["rr"]          for r in rows]), 4),
        }
        for sp, rows in by_split.items()
    }

    # --- Overall variant-level averages ---
    overall = {
        "n_variants":     len(per_variant),
        "recall_at_1":    round(mean([r["recall_at_1"] for r in per_variant]), 4),
        f"recall_at_{k}": round(mean([r["recall_at_k"] for r in per_variant]), 4),
        "mrr":            round(mean([r["rr"]          for r in per_variant]), 4),
    }

    # --- Overall fused (group-level) averages ---
    fused_overall = {
        "n_groups":           len(per_group),
        "recall_at_1":        round(mean([g["recall_at_1"] for g in per_group]), 4),
        f"recall_at_{k}":     round(mean([g["recall_at_k"] for g in per_group]), 4),
        "mrr":                round(mean([g["rr"]          for g in per_group]), 4),
        "consistency_at_1":   round(mean([
            1.0 if g["all_variants_hit_at_1"] else 0.0 for g in per_group
        ]), 4),
        "fusion_strategy":    fusion_strategy,
    }

    return {
        "k":              k,
        "overall":        overall,
        "fused_overall":  fused_overall,
        "by_language":    lang_summary,
        "by_split":       split_summary,
        "per_variant":    per_variant,
        "per_group":      per_group,
        "note": (
            "Retrieval is semantic similarity only. "
            "Scores reflect embedding-space proximity, not factual truth."
        ),
    }
