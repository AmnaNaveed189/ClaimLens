"""CLI retrieval smoke test with optional variant-aware retrieval.

Modes
-----
Default (single claim):
    python scripts/retrieve.py "Schoolgirls fainted after HPV vaccine"
    python scripts/retrieve.py "Imran Khan ko shifa le gaye" --lang roman_ur

Variant mode (all variants of a group_id from claim_variants/data/):
    python scripts/retrieve.py --variants --group g001
    python scripts/retrieve.py --variants --group g001 --fusion max --json

Batch variant mode (every group):
    python scripts/retrieve.py --variants --all-groups
    python scripts/retrieve.py --variants --all-groups --split dev

Note: UI language (--lang) is used only for display labels, not for ranking.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval import retrieve                                         # noqa: E402
from retrieval.variant_retrieval import (                            # noqa: E402
    group_variants,
    load_claim_variants,
    retrieve_variants,
)
from evaluation.metrics import recall_at_k, reciprocal_rank          # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("claimlens.retrieve_cli")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _print_hit(i: int, item: dict, *, show_variant_scores: bool = False) -> None:
    print(f"\n  {i}. {item['article_id']}  sim={item['similarity']:.4f}", end="")
    if show_variant_scores and item.get("variant_scores"):
        parts = ", ".join(
            f"{k}={v:.4f}" for k, v in item["variant_scores"].items()
        )
        print(f"  [{parts}]", end="")
    print()
    print(f"     {item.get('title') or '(no title)'}")
    src  = item.get("source") or ""
    lang = item.get("article_language") or item.get("language") or ""
    url  = item.get("url") or "(no url)"
    print(f"     {src} | lang={lang}")
    print(f"     {url}")
    if item.get("found_in_variants"):
        print(f"     found_in: {', '.join(item['found_in_variants'])}")


def _print_variant_block(variant: dict, correct_ids: list[str] | None = None) -> None:
    """Print what was actually retrieved for one language variant."""
    cid   = variant.get("claim_id", "?")
    lang  = variant.get("language", "?")
    style = variant.get("spelling_style", "primary")
    label = f"{lang}" + ("_alt" if style != "primary" else "")
    correct = set(correct_ids or [])

    print(f"\n  [{label}]  claim_id={cid}")
    print(f"    claim text : {variant.get('text', '')[:110]}")

    hits = variant.get("hits") or []
    if not hits:
        print("    retrieved  : (nothing above threshold)")
        return

    for rank, hit in enumerate(hits, 1):
        aid   = hit["article_id"]
        sim   = hit["similarity"]
        title = hit.get("title") or "(no title)"
        src   = hit.get("source") or ""
        # Mark whether this hit is the correct article
        correct_mark = " ✓ CORRECT" if aid in correct else ""
        print(f"    [{rank}] {aid}  sim={sim:.4f}{correct_mark}")
        print(f"         {title}")
        print(f"         source={src}")


# ---------------------------------------------------------------------------
# Single-claim mode (original behaviour, enhanced output)
# ---------------------------------------------------------------------------

def _run_single(args: argparse.Namespace) -> None:
    claim = " ".join(args.claim)
    payload = retrieve(claim, top_k=args.top_k)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    prepared = payload.get("prepared") or {}
    print(f"\nClaim   : {prepared.get('original') or claim}")
    print(f"Detected: {prepared.get('detected_language')}")
    print(f"Model   : {payload.get('model_name')}")
    if payload.get("error") == "empty":
        print("Claim is too short (minimum 8 characters).")
        return
    results = payload.get("results") or []
    if not results:
        print("No results above threshold.")
        return
    print(f"\nTop {len(results)} results:")
    for i, item in enumerate(results, 1):
        _print_hit(i, item)


# ---------------------------------------------------------------------------
# Variant mode (single group)
# ---------------------------------------------------------------------------

def _run_group(group_id: str, args: argparse.Namespace) -> None:
    all_claims = load_claim_variants()
    groups = group_variants(all_claims)
    recs = groups.get(group_id)
    if not recs:
        logger.error("Group %r not found. Available groups: %s", group_id, sorted(groups)[:10])
        sys.exit(1)

    result = retrieve_variants(
        recs,
        top_k=args.top_k * 2,
        min_similarity_per_variant=0.0,
        fusion_strategy=args.fusion,
        final_top_k=args.top_k,
        final_min_similarity=0.0,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    correct = result.get("correct_article_ids") or []
    ranked  = result.get("ranked_ids") or []

    print(f"\n=== Group: {group_id} ===")
    print(f"Correct article(s): {', '.join(correct)}")
    print(f"Split: {result.get('split') or '—'}")
    print(f"Fusion strategy: {args.fusion}")

    print(f"\n--- Per-variant retrieval ---")
    for v in result.get("variants") or []:
        _print_variant_block(v, correct_ids=correct)

    fused = result.get("fused_results") or []
    print(f"\n--- Fused results (top {args.top_k}) ---")
    if not fused:
        print("  No results above threshold.")
    else:
        for i, hit in enumerate(fused, 1):
            _print_hit(i, hit, show_variant_scores=True)

    # Quick metrics
    r1 = recall_at_k(ranked, correct, 1)
    rk = recall_at_k(ranked, correct, args.top_k)
    rr = reciprocal_rank(ranked, correct)
    print(f"\nMetrics: Recall@1={r1:.2f}  Recall@{args.top_k}={rk:.2f}  RR={rr:.3f}")


# ---------------------------------------------------------------------------
# Batch variant mode (all groups)
# ---------------------------------------------------------------------------

def _run_all_groups(args: argparse.Namespace) -> None:
    from evaluation.variant_evaluation import run_variant_evaluation

    logger.info(
        "Running full variant evaluation (k=%d, fusion=%s, split=%s) …",
        args.top_k, args.fusion, args.split or "all",
    )
    report = run_variant_evaluation(
        k=args.top_k,
        fusion_strategy=args.fusion,
        split_filter=args.split or None,
    )

    if args.json:
        # Omit per_variant / per_group for brevity unless --verbose
        output = {k: v for k, v in report.items() if k not in ("per_variant", "per_group")}
        if args.verbose:
            output["per_variant"] = report["per_variant"]
            output["per_group"]   = report["per_group"]
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return

    k = report["k"]
    ov = report["overall"]
    fu = report["fused_overall"]

    print(f"\n{'='*60}")
    print(f"  ClaimLens — Variant-Aware Retrieval Evaluation")
    print(f"  k={k}  fusion={fu['fusion_strategy']}")
    print(f"{'='*60}")

    print(f"\n[Per-variant metrics — {ov['n_variants']} claim texts]")
    print(f"  Recall@1  : {ov['recall_at_1']:.4f}")
    print(f"  Recall@{k} : {ov[f'recall_at_{k}']:.4f}")
    print(f"  MRR       : {ov['mrr']:.4f}")

    print(f"\n[Fused group metrics — {fu['n_groups']} groups]")
    print(f"  Recall@1        : {fu['recall_at_1']:.4f}")
    print(f"  Recall@{k}       : {fu[f'recall_at_{k}']:.4f}")
    print(f"  MRR             : {fu['mrr']:.4f}")
    print(f"  Consistency@1   : {fu['consistency_at_1']:.4f}  (all variants hit)")

    print("\n[By language]")
    for lang, stats in sorted(report["by_language"].items()):
        rk_key = f"recall_at_{k}"
        print(
            f"  {lang:<18} n={stats['n']:<4} "
            f"R@1={stats['recall_at_1']:.4f}  "
            f"R@{k}={stats.get(rk_key, 0):.4f}  "
            f"MRR={stats['mrr']:.4f}"
        )

    print("\n[By split]")
    for sp, stats in sorted(report["by_split"].items()):
        rk_key = f"recall_at_{k}"
        print(
            f"  {sp:<10} n={stats['n']:<4} "
            f"R@1={stats['recall_at_1']:.4f}  "
            f"R@{k}={stats.get(rk_key, 0):.4f}  "
            f"MRR={stats['mrr']:.4f}"
        )

    if args.verbose:
        print("\n[Per-group detail]")
        for g in report["per_group"]:
            hit = "✓" if g["recall_at_1"] > 0 else "✗"
            cons = "★" if g["all_variants_hit_at_1"] else " "
            print(
                f"  {hit}{cons} {g['group_id']:<12} "
                f"R@1={g['recall_at_1']:.2f}  "
                f"R@{k}={g['recall_at_k']:.2f}  "
                f"RR={g['rr']:.3f}  "
                f"ranked={g['ranked_ids'][:3]}"
            )

    print(f"\n{report['note']}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ClaimLens retrieval CLI — single claim or variant-aware batch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("claim", nargs="*", help="Claim text (omit when using --variants)")
    p.add_argument("--lang", default="en", help="UI language for labels (en/ur/roman_ur)")
    p.add_argument("--json", action="store_true", help="Output JSON instead of formatted text")
    p.add_argument("--verbose", "-v", action="store_true", help="Include per-group detail in batch mode")

    # Variant mode flags
    p.add_argument("--variants", action="store_true", help="Enable variant-aware retrieval mode")
    p.add_argument("--group", metavar="GROUP_ID", help="Retrieve for a specific group_id")
    p.add_argument("--all-groups", action="store_true", help="Evaluate every group (batch)")
    p.add_argument("--split", metavar="SPLIT", help="Filter to train/dev/test split (batch only)")
    p.add_argument(
        "--fusion",
        choices=["max", "mean", "sum"],
        default="max",
        help="Score-fusion strategy across variants (default: max)",
    )
    p.add_argument(
        "--top-k", "-k",
        type=int, default=5,
        help="Number of results to return / Recall@K cutoff (default: 5)",
    )
    return p


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.variants:
        if args.all_groups:
            _run_all_groups(args)
        elif args.group:
            _run_group(args.group, args)
        else:
            parser.error("--variants requires either --group GROUP_ID or --all-groups")
    else:
        if not args.claim:
            parser.error("Provide claim text, or use --variants mode.")
        _run_single(args)


if __name__ == "__main__":
    main()
