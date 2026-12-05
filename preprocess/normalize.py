"""Light claim normalization for retrieval.

Original user text is always preserved for display. Roman Urdu is never
batch-transliterated into Urdu script.
"""
from __future__ import annotations

import html
import re
import unicodedata

from .language import detect_claim_language

# Conservative spelling variants seen in Pakistani social-media claims.
# Applied only to Latin (Roman Urdu / English) retrieval copies.
_VARIANT_PAIRS = [
    (r"\bhaspatal\b", "hospital"),
    (r"\bhaspital\b", "hospital"),
    (r"\bhospitaal\b", "hospital"),
    (r"\bhospitol\b", "hospital"),
    (r"\bwekseen\b", "vaccine"),
    (r"\bwekcin\b", "vaccine"),
    (r"\bteeka\b", "vaccine"),
    (r"\bteeke\b", "vaccine"),
    (r"\bshiifa\b", "shifa"),
    (r"\bshaifa\b", "shifa"),
    (r"\bimraan\b", "imran"),
    (r"\bislambad\b", "islamabad"),
    (r"\bislamaabad\b", "islamabad"),
    (r"\bkia\b", "kya"),
    (r"\bnhi\b", "nahi"),
    (r"\bnahin\b", "nahi"),
    (r"\bnai\b", "nahi"),
    (r"\bhy\b", "hai"),
    (r"\bhae\b", "hai"),
    (r"\blejaya\b", "le jaya"),
    (r"\bleja\b", "le ja"),
    (r"\bschoolgirls\b", "school girls"),
    (r"\bschoolgirl\b", "school girl"),
]

_VARIANT_RE = [(re.compile(pat, re.I), repl) for pat, repl in _VARIANT_PAIRS]
_SPACE_RE = re.compile(r"\s+")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _unicode_clean(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(ARABIC_DIGITS)
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def apply_roman_urdu_variants(text: str) -> str:
    out = text
    for pattern, repl in _VARIANT_RE:
        out = pattern.sub(repl, out)
    return out


def prepare_claim(raw_claim: str) -> dict:
    """Return original claim plus a retrieval-oriented copy."""
    original = _unicode_clean(raw_claim)
    language = detect_claim_language(original)
    retrieval = original
    if language in ("roman_ur", "en"):
        retrieval = apply_roman_urdu_variants(original)
    return {
        "original": original,
        "retrieval_text": retrieval,
        "detected_language": language,
    }
