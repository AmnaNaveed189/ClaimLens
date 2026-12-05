"""Detect English, Roman Urdu, or Urdu-script user claims.

Roman Urdu is an input/UI language only. Article corpus languages stay en/ur.
"""
from __future__ import annotations

import re

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

# High-signal Roman Urdu function words / spellings. Detection only — not a lexicon of claims.
ROMAN_URDU_MARKERS = {
    "kya", "kia", "hai", "hy", "hae", "nahi", "nahin", "nhi", "nai",
    "yeh", "ye", "woh", "wo", "mein", "main", "hum", "ham", "aap",
    "ka", "ki", "ke", "ko", "se", "aur", "or", "lekin", "magar", "toh",
    "kyun", "kyon", "walay", "wale", "wali", "hua", "hui", "huye",
    "kiye", "kiya", "liye", "liya", "apne", "unka", "unki", "uska",
    "galat", "sahi", "jhoot", "jhooth", "sach", "claim", "kehte",
    "kehta", "kehti", "bola", "boli", "video", "reel", "hospital",
    "haspatal", "haspital", "teeka", "teeke", "wekseen", "vaccine",
    "mulk", "pakistan", "lahore", "islamabad", "karachi", "imran",
    "khan", "shifa", "pims", "yeh", "wahan", "yahan", "abhi", "pehle",
    "baad", "ander", "bahar", "logon", "log", "larki", "larkiyan",
    "bachi", "bachiyan", "school", "schoolgirls", "shift", "leja",
    "lejaya", "gaya", "gayi", "gaye", "hua", "wali", "wala",
}

_TOKEN = re.compile(r"[A-Za-z]+")


def detect_claim_language(text: str) -> str:
    """Return 'ur', 'roman_ur', or 'en' for a user claim string."""
    raw = (text or "").strip()
    if not raw:
        return "en"

    urdu_chars = len(ARABIC_RE.findall(raw))
    latin_chars = len(LATIN_RE.findall(raw))
    letters = urdu_chars + latin_chars
    if letters == 0:
        return "en"

    if urdu_chars > 0 and urdu_chars >= max(8, int(0.35 * letters)):
        return "ur"
    if urdu_chars > latin_chars:
        return "ur"

    tokens = {t.lower() for t in _TOKEN.findall(raw)}
    hits = len(tokens & ROMAN_URDU_MARKERS)
    # Short mixed claims ("Imran Khan ko Shifa le gaye") still count.
    if hits >= 2 or (hits >= 1 and len(tokens) <= 8 and latin_chars >= 8):
        return "roman_ur"
    return "en"
