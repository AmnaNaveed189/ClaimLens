"""Variant-aware retrieval for ClaimLens.

Each claim group has up to four text variants:
  - claim_id ending _en     : English
  - claim_id ending _ur     : Urdu script
  - claim_id ending _ru     : Roman Urdu (primary)
  - claim_id ending _ru2    : Roman Urdu (alt spelling, from claims_roman_alt.jsonl)

retrieve_variants()  — run retrieval for a single group, all variants, fuse scores.
retrieve_claim_text()— thin wrapper: run retrieval on one piece of text, return hits.
load_claim_variants()— load all claim records from the exported claim_variants/ data.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from retrieval.retrieval import retrieve

logger = logging.getLogger("claimlens.variant_retrieval")

# ---------------------------------------------------------------------------
# Paths relative to project root (resolved at import time)
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent          # retrieval/
_ROOT = _HERE.parent                             # project root
VARIANTS_DATA = _ROOT / "claim_variants" / "data"
CLAIMS_JSONL      = VARIANTS_DATA / "claims.jsonl"
CLAIMS_ALT_JSONL  = VARIANTS_DATA / "claims_roman_alt.jsonl"


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        logger.warning("File not found: %s", path)
        return rows
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Bad JSON at %s line %s", path.name, lineno)
    return rows


def load_claim_variants(
    claims_path: Path | None = None,
    alt_path: Path | None = None,
) -> list[dict]:
    """Return all claim records from claims.jsonl + claims_roman_alt.jsonl.

    Each record is a dict with at least:
      claim_id, group_id, text, language, correct_article_ids, split.
    Alt records additionally carry spelling_style="alt".
    """
    main = _read_jsonl(claims_path or CLAIMS_JSONL)
    alt  = _read_jsonl(alt_path   or CLAIMS_ALT_JSONL)
    # Annotate alt records if they don't already have spelling_style
    for rec in alt:
        rec.setdefault("spelling_style", "alt")
    combined = main + alt
    logger.info(
        "Loaded %d main + %d alt claim variants (%d total)",
        len(main), len(alt), len(combined),
    )
    return combined


def group_variants(claims: list[dict]) -> dict[str, list[dict]]:
    """Index claim records by group_id -> list of variant records."""
    groups: dict[str, list[dict]] = {}
    for rec in claims:
        gid = rec.get("group_id") or rec.get("claim_id", "")
        groups.setdefault(gid, []).append(rec)
    return groups


# ---------------------------------------------------------------------------
# Per-text retrieval wrapper
# ---------------------------------------------------------------------------

def retrieve_claim_text(
    text: str,
    top_k: int = 10,
    min_similarity: float = 0.0,
) -> list[dict]:
    """Run the standard retrieval pipeline and return a list of hit dicts.

    Each hit contains: article_id, similarity, title, source, language,
    url, date, topic, text_cleaned, claim_idea.
    min_similarity=0.0 so we capture all candidates before fusion.
    """
    payload = retrieve(text, top_k=top_k, min_similarity=min_similarity)
    return payload.get("results") or []


# ---------------------------------------------------------------------------
# Score-fusion across variants
# ---------------------------------------------------------------------------

def _fuse_scores(
    variant_hits: dict[str, list[dict]],
    strategy: str = "max",
) -> list[dict]:
    """Merge per-variant hit lists into a single ranked list.

    strategy:
      "max"  — keep the highest similarity score for each article across variants.
      "mean" — average the similarity scores across variants that return the article.
      "sum"  — sum similarity scores (favours articles appearing in many variants).

    Returns hits sorted by fused score descending.
    """
    aggregated: dict[str, dict] = {}  # article_id -> aggregated record

    for lang, hits in variant_hits.items():
        for hit in hits:
            aid = hit["article_id"]
            score = hit["similarity"]
            if aid not in aggregated:
                # Copy metadata from first hit that mentions this article.
                aggregated[aid] = {
                    **hit,
                    "_scores": [score],
                    "_langs": [lang],
                }
            else:
                aggregated[aid]["_scores"].append(score)
                aggregated[aid]["_langs"].append(lang)

    results = []
    for aid, rec in aggregated.items():
        scores = rec["_scores"]
        if strategy == "max":
            fused = max(scores)
        elif strategy == "mean":
            fused = sum(scores) / len(scores)
        elif strategy == "sum":
            fused = sum(scores)
        else:
            raise ValueError(f"Unknown fusion strategy: {strategy!r}")

        results.append({
            **{k: v for k, v in rec.items() if not k.startswith("_")},
            "similarity": round(fused, 4),
            "variant_scores": {
                lang: round(s, 4)
                for lang, s in zip(rec["_langs"], rec["_scores"])
            },
            "found_in_variants": sorted(set(rec["_langs"])),
        })

    results.sort(key=lambda x: x["similarity"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def retrieve_variants(
    group_records: list[dict],
    top_k: int = 10,
    min_similarity_per_variant: float = 0.0,
    fusion_strategy: str = "max",
    final_top_k: int = 5,
    final_min_similarity: float = 0.28,
) -> dict:
    """Retrieve and fuse results for all variants of one claim group.

    Parameters
    ----------
    group_records : list[dict]
        All claim variant records for one group_id.
    top_k : int
        Number of candidates to retrieve per variant (wider net for fusion).
    min_similarity_per_variant : float
        Per-variant cutoff before fusion (0.0 = take all candidates).
    fusion_strategy : str
        "max" | "mean" | "sum"
    final_top_k : int
        Number of fused results to return.
    final_min_similarity : float
        Post-fusion similarity cutoff.

    Returns
    -------
    dict with keys:
      group_id, correct_article_ids, split,
      variants (list of per-variant raw hits),
      fused_results (top-k after fusion + cutoff),
      variant_scores_by_article (article_id -> per-language scores).
    """
    if not group_records:
        return {}

    gid = group_records[0].get("group_id", "unknown")
    correct_ids: list[str] = group_records[0].get("correct_article_ids") or []
    split = group_records[0].get("split", "")

    variant_hits: dict[str, list[dict]] = {}
    variant_meta: list[dict] = []

    for rec in group_records:
        lang = rec.get("language", "?")
        style = rec.get("spelling_style", "primary")
        # Build a stable per-variant key: e.g. "roman_ur", "roman_ur_alt"
        variant_key = lang if style == "primary" else f"{lang}_{style}"
        text = rec.get("text", "")
        if not text.strip():
            logger.warning("Empty text for %s, skipping.", rec.get("claim_id"))
            continue

        hits = retrieve_claim_text(text, top_k=top_k, min_similarity=min_similarity_per_variant)
        variant_hits[variant_key] = hits
        variant_meta.append({
            "claim_id": rec.get("claim_id"),
            "language": lang,
            "spelling_style": style,
            "variant_key": variant_key,
            "text": text,
            "top_hit_id": hits[0]["article_id"] if hits else None,
            "top_hit_title": hits[0].get("title", "") if hits else None,
            "top_hit_sim": hits[0]["similarity"] if hits else None,
            "n_hits": len(hits),
            # Full list so the CLI can show exactly what was retrieved per variant
            "hits": hits,
        })

    # Fuse
    fused = _fuse_scores(variant_hits, strategy=fusion_strategy)
    # Apply final cutoff and limit
    fused = [h for h in fused if h["similarity"] >= final_min_similarity][:final_top_k]

    return {
        "group_id": gid,
        "correct_article_ids": correct_ids,
        "split": split,
        "variants": variant_meta,
        "fused_results": fused,
        "ranked_ids": [h["article_id"] for h in fused],
    }
