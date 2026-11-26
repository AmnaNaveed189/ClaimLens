"""Audit selected URLs against extracted JSONL records and write a quality report."""
import csv, json
from pathlib import Path
from collections import Counter

def main():
    with open("article_urls.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    selected = [r for r in rows if (r.get("selected") or "").strip().lower() in {"yes","true","1","y"}]
    records = []
    p = Path("data/articles_raw.jsonl")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                if line.strip(): records.append(json.loads(line))
            except json.JSONDecodeError: pass
    
    # Use clean file for language and quality checks
    clean_records = []
    cp = Path("data/articles_clean.jsonl")
    if cp.exists():
        for line in cp.read_text(encoding="utf-8").splitlines():
            try:
                if line.strip(): clean_records.append(json.loads(line))
            except json.JSONDecodeError: pass
    
    by_id = {}
    for r in records:
        aid = r.get("article_id")
        if aid and len((r.get("text") or "").strip()) >= 120:
            by_id[aid] = r
    
    missing = [r for r in selected if r.get("article_id") not in by_id]
    
    # Check language distribution
    langs = Counter(r.get("language", "") for r in clean_records)
    
    # Check verdict field
    empty_verdict = [r.get("article_id") for r in clean_records if not r.get("verdict", "").strip()]
    
    # Check dates
    empty_dates = [r.get("article_id") for r in clean_records if not r.get("date", "").strip()]
    oldest_dates = [r.get("article_id") for r in clean_records if "Oldest" in r.get("date", "")]
    
    # Check titles
    empty_titles = [r.get("article_id") for r in clean_records if not r.get("title", "").strip()]
    
    report = {
        "selected_urls": len(selected),
        "valid_extracted_records": len(by_id),
        "missing_or_insufficient_records": len(missing),
        "duplicate_article_ids_in_raw_file": len(records) - len({r.get("article_id") for r in records}),
        "by_source": {},
        "missing_article_ids": [r.get("article_id") for r in missing],
        "empty_text_records": [r.get("article_id") for r in records if not (r.get("text") or "").strip()],
        "language_distribution": dict(langs),
        "empty_verdict_count": len(empty_verdict),
        "empty_verdict_ids": empty_verdict[:20],  # Limit to first 20
        "empty_date_count": len(empty_dates),
        "empty_date_ids": empty_dates[:20],
        "oldest_date_count": len(oldest_dates),
        "oldest_date_ids": oldest_dates[:20],
        "empty_title_count": len(empty_titles),
        "empty_title_ids": empty_titles[:20]
    }
    srcs = sorted({r.get("source","") for r in selected})
    for src in srcs:
        group = [r for r in selected if r.get("source","")==src]
        ok = sum(r.get("article_id") in by_id for r in group)
        report["by_source"][src] = {"selected":len(group),"extracted":ok,"missing":len(group)-ok}
    Path("data").mkdir(exist_ok=True)
    Path("data/quality_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
