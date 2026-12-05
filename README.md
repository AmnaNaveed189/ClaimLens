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


## Retrieval

Given a claim in English, Urdu, or Roman Urdu, ClaimLens retrieves the most semantically similar fact-check articles from the 131-article corpus (Soch Fact Check 101, iVerify Pakistan 30). Retrieval is **zero-shot**: a pretrained multilingual embedding model plus cosine similarity. No model is trained or fine-tuned.

> Scores are **semantic similarity, not truth**. Retrieval says "this article is about the same claim", not whether the claim is true.

### How it works

```
user claim
  -> preprocess/   unicode clean-up, language detection (en / roman_ur / ur),
                   light Roman Urdu spelling normalization (retrieval copy only)
  -> retrieval/    embed with "query: " prefix  ->  cosine vs. article vectors  ->  top-K
  -> scripts/retrieve.py
```

Each article is embedded **once** as `title + claim_idea + text_cleaned` (truncated to 2,200 characters, and to 512 tokens by the model) with the `passage: ` prefix. Vectors are L2-normalized, so cosine similarity is a dot product. Article vectors are stored in `data/embeddings.npz`, aligned with the order of `article_id` in `data/articles_clean.jsonl`.

### Hugging Face model

| Setting | Value |
| --- | --- |
| Primary model | [`intfloat/multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small) (384-dim, ~118M parameters, ~470 MB download) |
| Fallback model | [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (used automatically if the primary model cannot load) |
| Loaded with | `transformers` (`AutoTokenizer` / `AutoModel`), mean pooling, L2 normalization |
| Prefixes | `query: ` for claims, `passage: ` for articles (required by E5 models; added automatically) |
| Device | GPU if `torch.cuda.is_available()`, otherwise CPU (CPU is fine for 131 articles) |

**First run needs internet.** The model is downloaded from the Hugging Face Hub and cached locally:

- Linux/macOS: `~/.cache/huggingface/hub`
- Windows: `C:\Users\<you>\.cache\huggingface\hub`

After the first download you can work offline:

```bash
# Linux/macOS
export HF_HUB_OFFLINE=1
# Windows PowerShell
$env:HF_HUB_OFFLINE = "1"
```

The "unauthenticated requests to the HF Hub" warning is harmless. To silence it and get higher rate limits, create a free token at huggingface.co/settings/tokens and set `HF_TOKEN` (`export HF_TOKEN=...` or `$env:HF_TOKEN="..."`). The model is public, so no token is required.

To use a different model, change `PREFERRED_MODEL` in `config.py` (add it to `E5_MODELS` if it needs `query:`/`passage:` prefixes, e.g. `intfloat/multilingual-e5-base`) and **rebuild the index**.

### Setup

Python 3.10+ is recommended (the code uses `X | None` type syntax). Run everything from the project root (the folder containing `config.py`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs `torch`, `transformers`, `numpy`, `fastapi`, `uvicorn`, `jinja2`, and `huggingface_hub`. If you only need CPU, install the CPU build of PyTorch from pytorch.org first to save disk space.

### Build the embedding index

```bash
python scripts/build_index.py
```

This writes `data/embeddings.npz` and `data/index_meta.json` (model name, embedding size, article count, timestamp). It does not modify `articles_raw.jsonl` or `articles_clean.jsonl`.

**Rebuild the index whenever** you change the corpus (`articles_clean.jsonl`), the embedding model, `MAX_PASSAGE_CHARS`, or the way `passage_text()` builds a passage. A stale index silently returns wrong results. The committed `data/embeddings.npz` was built with `intfloat/multilingual-e5-small` on 131 articles.

### Run a search

Command line (single claim):

```bash
python scripts/retrieve.py "Schoolgirls fainted due to HPV vaccination campaign in Pakistan"
python scripts/retrieve.py "Imran Khan ko Shifa hospital le jaya gaya"
python scripts/retrieve.py "عمران خان کو شفا ہسپتال منتقل کیا گیا"
python scripts/retrieve.py "..." --json          # machine-readable output
```

Variant-aware mode (uses the English / Urdu / Roman Urdu versions of each claim group in `claim_variants/data/`):

```bash
python scripts/retrieve.py --variants --group g001
python scripts/retrieve.py --variants --group g001 --fusion max --json
python scripts/retrieve.py --variants --all-groups --split dev
```

### Python API

```python
from retrieval import retrieve

result = retrieve("Petrol hit Rs 400 per litre during Imran Khan's government", top_k=5)
for hit in result["results"]:
    print(hit["article_id"], hit["similarity"], hit["title"])
```

### Configuration (`config.py`)

| Name | Default | Meaning |
| --- | --- | --- |
| `PREFERRED_MODEL` / `FALLBACK_MODEL` | e5-small / MiniLM | Embedding models (see above) |
| `TOP_K` | 5 | Number of results returned |
| `MIN_SIMILARITY` | 0.28 | Minimum cosine score to keep a result. **Not effective with E5 models**, see Known limitations |
| `MAX_PASSAGE_CHARS` | 2200 | Characters of each article embedded |
| `MAX_QUERY_CHARS` | 800 | Characters of the claim embedded |
| `EMBED_BATCH_SIZE` | 8 | Batch size when building the index |

## Evaluation

Retrieval is evaluated on the claim-variant dataset (`claim_variants/data/claims.jsonl` + `claims_roman_alt.jsonl`): 151 claim groups, each with an English, Urdu, Roman Urdu, and alternative-spelling Roman Urdu version. Splits are by group, so all variants of a claim stay in the same split. The article corpus is the same for both splits. No parameters were tuned on the test split.

Run from the project root:

```bash
python scripts/evaluate_variants.py dev     # 106 groups, 424 queries
python scripts/evaluate_variants.py test    # 45 groups, 180 queries
```

Each run prints a summary and saves the full per-query output to `data/eval_<split>.json` (ranked IDs, similarity scores, per-language and per-group metrics). A small smoke test with 6 hand-written queries is also available:

```bash
python scripts/evaluate.py
```

Do not run `python evaluation/variant_evaluation.py` directly; it is a library module and fails with `No module named 'config'`. Use the scripts above.

### Metrics

- **Hit@K**: at least one correct article is in the top K. Easiest to interpret.
- **Recall@K**: fraction of the correct articles found in the top K. Twenty groups have two correct articles, so Recall@1 can be at most 0.5 for them.
- **MRR**: mean reciprocal rank of the first correct article.
- **Per-variant** rows treat each language version as an independent query. This is what the app does, so it is the number to report as system performance.
- **Fused (oracle)** rows combine the top results of all four variants of a group (max-score fusion). The app never has all four variants, so this is an upper bound, not a deployable result.
- **Consistency@1** is the fraction of groups where every language variant ranks a correct article first.

### Verification summary

Retrieval was verified end-to-end against `data/embeddings.npz` (131 articles, 384-dim `intfloat/multilingual-e5-small` vectors):
- **Index & preprocessing checks**: verified 1-to-1 `article_id` alignment between `data/articles_clean.jsonl` and `data/embeddings.npz`, Unicode/Roman Urdu normalization, and short-query guards.
- **Smoke & variant evaluations**: verified `scripts/evaluate.py` (6 cross-language queries: `Recall@5 = 1.0`, `MRR = 1.0`) and `scripts/evaluate_variants.py` on both `dev` (424 queries) and `test` (180 queries, `Hit@5 = 0.950`, `Recall@5 = 0.939`, `MRR = 0.889`).

### Results (`intfloat/multilingual-e5-small`, K = 5)

Per-variant (what a user would experience):

| Split | Queries | Hit@1 | Hit@5 | Recall@1 | Recall@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| Dev | 424 | 0.837 | 0.939 | 0.777 | 0.932 | 0.879 |
| Test | 180 | 0.844 | 0.950 | 0.792 | 0.939 | 0.889 |

By language (Recall@5 / MRR):

| Query language | Dev (n=106 each) | Test (n=45 each) |
| --- | --- | --- |
| English | 1.000 / 0.963 | 0.967 / 0.967 |
| Urdu | 0.939 / 0.850 | 0.944 / 0.885 |
| Roman Urdu | 0.896 / 0.858 | 0.922 / 0.859 |
| Roman Urdu (alt spelling) | 0.892 / 0.844 | 0.922 / 0.843 |

Oracle fusion across the four variants (upper bound): dev Recall@1 0.892 / MRR 0.981 / Consistency@1 0.623; test Recall@1 0.922 / MRR 0.989 / Consistency@1 0.644.

Takeaways: dev and test agree within about one point, English is the strongest language, and quality drops for Urdu and especially Roman Urdu. The test split has only 45 groups, so differences of a few points between languages are not statistically meaningful.

### Known limitations

- **Similarity threshold is not meaningful.** E5 similarities are compressed into a narrow band: unrelated articles score about 0.84 against each other. The mean top-1 score is 0.87 when the answer is correct and 0.85 when it is wrong, so `MIN_SIMILARITY = 0.28` never filters anything and the app always returns K results, even for claims that are not in the corpus. Treat scores as rankings, not probabilities. Showing a rank or a coarse High/Medium/Low label is safer than showing raw numbers.
- **No out-of-corpus test.** The dataset only contains claims that have a matching article, so the "no match found" case has not been evaluated.
- **Hub articles.** A few generic articles (for example `soch_0104`, `soch_0030`, `soch_0013`, `soch_0010`) appear in the top 5 of many unrelated queries and take the top spot when a Roman Urdu claim has no strong lexical match.
- **Roman Urdu spelling.** Normalization is a small hand-written dictionary. Claims with uncommon spellings (for example `nehron`, `chuhe`, `shaadi`) are the most common failures.
- **Cross-script matches.** An English claim can miss an Urdu-language article that covers the same story.
- **Truncation.** Only the first 2,200 characters (about 512 tokens) of each article are embedded, so content near the end of long articles is not searchable.
- **Near-duplicate articles.** Sibling articles about the same person or event (for example several "Imran Khan release" fact-checks) are sometimes swapped at rank 1.
- **No baseline yet.** The embedding model has not been compared with BM25 or another model.

## Project structure

```
ClaimLens/
  config.py                 paths and retrieval settings
  requirements.txt
  scraper.py, cleaner.py, audit_dataset.py     data preparation
  preprocess/               language detection, claim normalization
  retrieval/                corpus loading, embedder, index, ranking, retrieve(), variant fusion
  llm/                      placeholder for post-retrieval verification (llm.py)
  evaluation/               metrics, smoke evaluation, variant evaluation
  scripts/                  build_index.py, retrieve.py, evaluate.py, evaluate_variants.py
  ui/                       placeholder for future UI (ui.py)
  claim_variants/           reviewed claims, export and validation scripts
  data/                     articles_*.jsonl, embeddings.npz, index_meta.json, eval_dev.json, eval_test.json
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'config'` | Run commands from the project root and call the files in `scripts/` (not files inside `retrieval/` or `evaluation/` directly) |
| `Embedding index missing ... Run: python scripts/build_index.py` | Build the index (see above) |
| Model download fails or hangs | Check internet access to huggingface.co, or set `HF_ENDPOINT` to a mirror; once cached, use `HF_HUB_OFFLINE=1` |
| Results look wrong after editing the corpus or model | Rebuild the index; check `data/index_meta.json` for the model name and article count |
| `embeddings.npz is misaligned with article_ids` | The index was built from a different corpus; rebuild it |
| Slow first query in the app | The model loads on the first request and is then cached in memory |

### Current dataset inventory

The checked-in export currently contains approximately:

- 131 article records in each article JSONL corpus.
- 151 claim groups: 453 main claims (151 per language).
- 151 alternative Roman Urdu claims.
- 1,419 labeled claim/article pairs.
- 18 seed groups: 54 seed claims and 35 seed articles.

These are counts for the current snapshot; they change when the source data is updated and re-exported.
