# ClaimLens

An AI-powered cross-language fact-checking system that matches claims to fact-check articles across multiple languages.

## Data overview

ClaimLens has two related data workflows:

1. **Article collection and cleaning** creates the article corpus in `data/`.
2. **Claim-variant dataset preparation** connects reviewed claims to articles and exports labeled claim/article pairs in `claim_variants/`.

The shared key between claims and articles is `article_id`. Keep IDs stable when editing or adding data.

## Article collection and cleaning

Run these commands from the `ClaimLens` directory (the directory containing this README):

```bash
python scraper.py
python cleaner.py
python audit_dataset.py
```

### Article workflow

1. `article_urls.csv` lists candidate sources and URLs. The scraper processes rows marked selected.
2. `scraper.py` fetches or reuses cached HTML and writes extracted records to `data/articles_raw.jsonl`. It also records scrape status and recovery information in `data/`.
3. `cleaner.py` reads the raw records and writes `data/articles_clean.jsonl`.
4. `audit_dataset.py` checks selected URLs against extracted records and writes `data/quality_report.json`.

JSONL means **JSON Lines**: each non-empty line is one independent JSON object.

Each record in `data/articles_clean.jsonl` has article metadata such as `article_id`, `title`, `language`, `topic`, `source`, `url`, `date`, `claim_idea`, `notes`, and `verdict`. It also contains:

- `text_raw`: the extracted article text before cleaning.
- `text_cleaned`: normalized text for downstream search or analysis.
- `quality`: text counts and basic completeness indicators.

The cleaner preserves the raw text, normalizes common punctuation and Urdu characters, removes selected boilerplate and URLs/emails, and removes duplicate lines. It is intentionally conservative: it does not aggressively stem, transliterate, or remove stopwords. Metadata can be blank when the source page does not provide it.

## Claim-variant dataset

The claim-variant workflow is in `claim_variants/`. Its reviewed source is `claims_review.csv`; the generated files are in `claim_variants/data/`.

`claim_variants/data/articles.jsonl` is the article corpus used by the claim dataset. The exporter reads it to check article references and to create the seed article subset; it does **not** create this file. Claim/article connections use each article's `article_id`.

### Reviewing claims

Each row in `claims_review.csv` represents one underlying claim group:

- `group_id` identifies the same claim across languages.
- `claim_en`, `claim_ur`, and `claim_roman_ur` contain English, Urdu-script, and Roman Urdu versions.
- `claim_roman_ur_alt` optionally contains another Roman Urdu spelling.
- `correct_article_ids` contains the relevant article ID or IDs, separated by semicolons.
- `hard_negatives` contains related but incorrect article matches, also separated by semicolons.
- `split` assigns the group to a dataset split such as `train`, `dev`, or `test`. All language versions of a group should stay in the same split to prevent data leakage.
- `is_multi_part` marks claims made up of multiple assertions.
- For a multipart claim, each `sub_claims_*` field contains sub-claims separated by `||`. The exporter aligns them in order with the article IDs in `correct_article_ids`.
- `seed_v0.1` marks rows included in the small seed dataset.
- `review_status` controls export: rows marked `drop` are skipped.

Review the CSV before exporting. In particular, check that article IDs exist, correct articles and hard negatives do not overlap, and each variant expresses the same underlying claim.

### Exporting and validating

Run these commands from `claim_variants/`:

```bash
python export_dataset.py --version v0.2
python validate_data.py
```

The version argument is optional; the script defaults to `v0.1`. Exporting rewrites the generated JSONL files and `data/VERSION`, so review the CSV first and use the version label intended for that export.

The exporter creates:

| File | Purpose |
| --- | --- |
| `data/claims.jsonl` | One record per language-specific claim. Each includes `claim_id`, `group_id`, `text`, `language`, `correct_article_ids`, `hard_negatives`, `is_multi_part`, `sub_claims`, and `split`. |
| `data/pairs.jsonl` | One labeled claim/article relationship per row. `label: 1` means a correct article; `label: 0` means a hard negative. |
| `data/claims_roman_alt.jsonl` | Optional alternative Roman Urdu spellings, marked with `spelling_style: "alt"`. |
| `data/seed_claims.jsonl` | The smaller set of claims marked `seed_v0.1=yes`. The export retains at most the first hard negative per seed claim. |
| `data/seed_articles.jsonl` | Articles referenced as correct or hard-negative matches by the seed claims. |
| `data/VERSION` | Version label supplied to the exporter. |

For multipart claims, `sub_claims` entries have a `text` and corresponding `article_id`. The full claim still has all of its correct article IDs.

The seed files are optional convenience datasets for quick demos or smoke tests. They are not a replacement for the complete `claims.jsonl`, `pairs.jsonl`, or article corpus.

`validate_data.py` checks claim IDs, the three expected language variants per group, shared splits and labels across variants, article references, hard-negative conflicts, and selected language/text conditions. It exits with an error status if it finds validation errors; warnings (for example, a very short claim or a claim too close to an article title) should also be reviewed.

### Current dataset inventory

The checked-in export currently contains approximately:

- 131 article records in each article JSONL corpus.
- 151 claim groups: 453 main claims (151 per language).
- 151 alternative Roman Urdu claims.
- 1,419 labeled claim/article pairs.
- 18 seed groups: 54 seed claims and 35 seed articles.

These are counts for the current snapshot; they change when the source data is updated and re-exported.
