"""Step 3: checks the exported files. Fix every ERROR before handing over to the team."""
import json, re, sys, difflib
from collections import Counter, defaultdict
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
arts = {a["article_id"]: a for a in L("data/articles.jsonl")}
claims = L("data/claims.jsonl"); pairs = L("data/pairs.jsonl")
err, warn = [], []
ids = [c["claim_id"] for c in claims]
if len(ids) != len(set(ids)): err.append("duplicate claim_id")
g = defaultdict(list)
for c in claims: g[c["group_id"]].append(c)
for gid, cs in g.items():
    if sorted(c["language"] for c in cs) != ["en", "roman_ur", "ur"]: err.append(f"{gid}: not exactly en/ur/roman_ur")
    if len({c["split"] for c in cs}) != 1: err.append(f"{gid}: variants in DIFFERENT splits (leakage!)")
    if len({tuple(c["correct_article_ids"]) for c in cs}) != 1: err.append(f"{gid}: variants have different labels")
    if cs[0]["is_multi_part"] and len(cs[0]["correct_article_ids"]) < 2: err.append(f"{gid}: multi-part needs 2 articles")
for c in claims:
    t = c["text"]
    if not t: err.append(f"{c['claim_id']}: empty text"); continue
    for x in c["correct_article_ids"] + c["hard_negatives"]:
        if x not in arts: err.append(f"{c['claim_id']}: unknown article {x}")
    if set(c["correct_article_ids"]) & set(c["hard_negatives"]): err.append(f"{c['claim_id']}: hard negative is also correct")
    if c["language"] == "ur" and re.search(r"[A-Za-z]", t): warn.append(f"{c['claim_id']}: Latin letters inside Urdu text")
    if c["language"] == "ur" and re.search(r"[يك]", t): err.append(f"{c['claim_id']}: Arabic yeh/kaf found (normalise)")
    if c["language"] == "roman_ur" and re.search(r"[^\x00-\x7f]", t): warn.append(f"{c['claim_id']}: non-ASCII in Roman Urdu")
    if c["language"] == "en":
        title = arts[c["correct_article_ids"][0]]["title"].lower()
        if difflib.SequenceMatcher(None, t.lower(), title).ratio() > 0.75: warn.append(f"{c['claim_id']}: too close to article title")
    if len(t.split()) < 4: warn.append(f"{c['claim_id']}: very short claim")
for p in pairs:
    if p["article_id"] not in arts: err.append(f"pair unknown article {p['article_id']}")
n_groups = len(g)
print("groups:", n_groups, "| claims:", len(claims), "| pairs:", len(pairs))
print("split (groups):", Counter(cs[0]["split"] for cs in g.values()))
print("multi-part groups:", sum(cs[0]["is_multi_part"] for cs in g.values()))
print("article language of correct article:", Counter(arts[cs[0]["correct_article_ids"][0]]["language"] for cs in g.values()))
print("articles never used as a correct answer:", len(set(arts) - {x for c in claims for x in c["correct_article_ids"]}))
print(f"\nERRORS: {len(err)}"); [print("  ERROR", e) for e in err]
print(f"WARNINGS: {len(warn)}"); [print("  warn ", w) for w in warn[:40]]
sys.exit(1 if err else 0)
