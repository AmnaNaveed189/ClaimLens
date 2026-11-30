"""Step 2 (run AFTER you finish reviewing claims_review.csv):
   claims_review.csv -> data/claims.jsonl, data/pairs.jsonl, data/claims_roman_alt.jsonl, seed files
Usage:  python export_dataset.py --version v0.2"""
import argparse, csv, json
ap = argparse.ArgumentParser(); ap.add_argument("--version", default="v0.1"); a = ap.parse_args()
LANGS = [("en", "claim_en", "sub_claims_en"), ("ur", "claim_ur", "sub_claims_ur"), ("roman_ur", "claim_roman_ur", "sub_claims_roman_ur")]
SUFFIX = {"en": "en", "ur": "ur", "roman_ur": "ru"}
rows = list(csv.DictReader(open("claims_review.csv", encoding="utf-8-sig")))
claims, pairs, alt, seed_claims = [], [], [], []
for r in rows:
    if r["review_status"].strip().lower() == "drop": continue
    cids = [x for x in r["correct_article_ids"].split(";") if x]
    hns = [x for x in r["hard_negatives"].split(";") if x]
    multi = r["is_multi_part"] == "yes"
    for lang, col, sub_col in LANGS:
        sub = []
        if multi:
            parts = [p.strip() for p in r[sub_col].split("||")]
            sub = [{"text": t, "article_id": aid} for t, aid in zip(parts, cids)]
        c = {"claim_id": f"{r['group_id']}_{SUFFIX[lang]}", "group_id": r["group_id"], "text": r[col].strip(),
             "language": lang, "correct_article_ids": cids, "hard_negatives": hns, "is_multi_part": multi,
             "sub_claims": sub, "split": r["split"]}
        claims.append(c)
        for aid in cids: pairs.append({"claim_id": c["claim_id"], "article_id": aid, "label": 1})
        for aid in hns:  pairs.append({"claim_id": c["claim_id"], "article_id": aid, "label": 0})
        if r["seed_v0.1"] == "yes":
            seed_claims.append({**c, "hard_negatives": hns[:1]})
    if r["claim_roman_ur_alt"].strip():
        alt.append({"claim_id": f"{r['group_id']}_ru2", "group_id": r["group_id"], "text": r["claim_roman_ur_alt"].strip(),
                    "language": "roman_ur", "spelling_style": "alt", "correct_article_ids": cids, "split": r["split"]})
def dump(fn, items):
    with open(fn, "w", encoding="utf-8") as f:
        for x in items: f.write(json.dumps(x, ensure_ascii=False) + "\n")
dump("data/claims.jsonl", claims); dump("data/pairs.jsonl", pairs); dump("data/claims_roman_alt.jsonl", alt)
# seed set
need = {x for c in seed_claims for x in c["correct_article_ids"] + c["hard_negatives"]}
arts = [json.loads(l) for l in open("data/articles.jsonl", encoding="utf-8")]
dump("data/seed_articles.jsonl", [x for x in arts if x["article_id"] in need]); dump("data/seed_claims.jsonl", seed_claims)
open("data/VERSION", "w").write(a.version + "\n")
print(f"{a.version}: claims={len(claims)} pairs={len(pairs)} roman_alt={len(alt)} seed_claims={len(seed_claims)} seed_articles={len(need)}")
