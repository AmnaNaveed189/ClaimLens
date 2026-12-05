"""ClaimLens paths and retrieval defaults. No trained LLM — pretrained embeddings only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_JSONL = DATA_DIR / "articles_clean.jsonl"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npz"
INDEX_META_PATH = DATA_DIR / "index_meta.json"
QUERIES_PATH = DATA_DIR / "queries.jsonl"

PREFERRED_MODEL = "intfloat/multilingual-e5-small"
FALLBACK_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_MODELS = {"intfloat/multilingual-e5-small", "intfloat/multilingual-e5-base"}

MAX_PASSAGE_CHARS = 2200
MAX_QUERY_CHARS = 800
EMBED_BATCH_SIZE = 8
TOP_K = 5
MIN_SIMILARITY = 0.28
SNIPPET_CHARS = 420

UI_DIR = ROOT / "ui"
TEMPLATES_DIR = UI_DIR / "templates"
STATIC_DIR = UI_DIR / "static"

SUPPORTED_UI_LANGS = ("en", "roman_ur", "ur")
DEFAULT_UI_LANG = "en"
