"""Thin helper around the cleaned JSONL corpus. Does not invent records."""
from retrieval.corpus import load_articles

__all__ = ["load_articles"]
