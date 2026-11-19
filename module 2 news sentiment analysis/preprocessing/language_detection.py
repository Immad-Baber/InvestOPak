"""Language detection tailored for Pakistani financial news (English, Urdu, Roman Urdu, Mixed).

Does NOT rely on a generic language detector for Roman Urdu; instead combines:
1. Unicode Arabic/Urdu script ratio detection (`ur` / `MIXED`).
2. High-specificity Roman Urdu lexical & grammatical markers contrasted against
   English function/financial vocabulary (`roman_ur` / `MIXED`).
3. Explicit `UNKNOWN` fallback for very short, noisy, or ambiguous text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_WORD_RE = re.compile(r"[a-zA-Z]{2,}")

# High-specificity Roman Urdu function/grammatical & business words (unlikely to appear in pure English)
ROMAN_URDU_MARKERS = frozenset(
    {
        "hai", "hain", "tha", "thi", "thay", "hoga", "hogi", "honge", "hua", "hui",
        "nahi", "nahin", "kya", "kyun", "kyunki", "aur", "lekin", "magar", "phir",
        "mein", "main", "par", "pe", "se", "ko", "ka", "ki", "ke", "ne", "tak",
        "kar", "karna", "karke", "kiya", "kiye", "karne", "raha", "rahi", "rahe",
        "gaya", "gayi", "gaye", "diya", "diye", "liya", "liye", "wala", "wali", "wale",
        "bhi", "bohat", "bahut", "zyada", "ziyada", "kam", "abhi", "yeh", "woh", "unhon",
        "munafa", "nuqsan", "qarz", "qarza", "mehangai", "sarmayakari", "qeemtain",
        "qeemat", "izafa", "kami", "hukumat", "wazir", "khazana", "maishat", "karobar",
        "sarmaya", "mandi", "tezi", "mandi", "hasas", "share", "khabar", "aaj", "kal",
        "barh", "gira", "girawat", "mutawaqqo", "elan", "jaari", "manzoor", "faisla",
    }
)

# Common English stopwords + core financial words
ENGLISH_MARKERS = frozenset(
    {
        "the", "of", "to", "and", "in", "for", "on", "with", "at", "by", "from", "as",
        "is", "are", "was", "were", "be", "been", "has", "have", "had", "will", "would",
        "that", "this", "its", "their", "after", "over", "under", "amid", "against",
        "profit", "loss", "earnings", "dividend", "market", "stock", "shares", "index",
        "bank", "banks", "oil", "gas", "cement", "power", "energy", "growth", "decline",
        "inflation", "rate", "interest", "policy", "pakistan", "psx", "kse", "imf", "sbp",
        "quarter", "fiscal", "year", "percent", "billion", "million", "rupee", "rupees",
        "exports", "imports", "revenue", "sales", "tax", "budget", "economy", "economic",
        "company", "limited", "board", "announces", "reports", "rises", "falls", "surges",
        "drops", "gains", "slips", "posts", "approves", "signs", "deal", "agreement",
    }
)


@dataclass(frozen=True)
class LanguageDetectionResult:
    language: str  # "en", "ur", "roman_ur", "MIXED", "UNKNOWN"
    confidence: float
    urdu_script_ratio: float
    roman_urdu_hit_ratio: float
    english_hit_ratio: float
    method: str = "script_and_lexical_detector_v1"


def detect_language(text: str) -> LanguageDetectionResult:
    """Detect English, Urdu, Roman Urdu, Mixed, or Unknown language."""
    if not text or len(text.strip()) < 4:
        return LanguageDetectionResult(
            language="UNKNOWN",
            confidence=0.0,
            urdu_script_ratio=0.0,
            roman_urdu_hit_ratio=0.0,
            english_hit_ratio=0.0,
        )

    cleaned = text.strip()
    alpha_chars = [c for c in cleaned if c.isalpha()]
    if len(alpha_chars) < 3:
        return LanguageDetectionResult(
            language="UNKNOWN",
            confidence=0.0,
            urdu_script_ratio=0.0,
            roman_urdu_hit_ratio=0.0,
            english_hit_ratio=0.0,
        )

    urdu_chars = len(URDU_SCRIPT_RE.findall(cleaned))
    latin_chars = sum(1 for c in alpha_chars if "a" <= c.lower() <= "z")
    total_script_chars = max(urdu_chars + latin_chars, 1)

    urdu_ratio = urdu_chars / total_script_chars
    latin_ratio = latin_chars / total_script_chars

    # 1. Pure Urdu script or Urdu+Latin mixed
    if urdu_ratio >= 0.70:
        return LanguageDetectionResult(
            language="ur",
            confidence=round(min(0.99, 0.75 + 0.24 * urdu_ratio), 4),
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=0.0,
            english_hit_ratio=round(latin_ratio, 4),
        )
    if urdu_ratio >= 0.15 and latin_ratio >= 0.15:
        return LanguageDetectionResult(
            language="MIXED",
            confidence=round(min(0.95, 0.65 + 0.30 * min(urdu_ratio, latin_ratio) * 2), 4),
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=0.0,
            english_hit_ratio=round(latin_ratio, 4),
        )

    # 2. Latin script analysis: English vs Roman Urdu vs Mixed
    tokens = [t.lower() for t in LATIN_WORD_RE.findall(cleaned)]
    if len(tokens) < 2:
        return LanguageDetectionResult(
            language="UNKNOWN",
            confidence=0.25,
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=0.0,
            english_hit_ratio=0.0,
        )

    roman_hits = sum(1 for t in tokens if t in ROMAN_URDU_MARKERS)
    eng_hits = sum(1 for t in tokens if t in ENGLISH_MARKERS)
    n_tok = len(tokens)
    roman_ratio = roman_hits / n_tok
    eng_ratio = eng_hits / n_tok

    # Require multiple distinct Roman Urdu markers to avoid false positives on short acronyms/names
    distinct_roman = len({t for t in tokens if t in ROMAN_URDU_MARKERS})

    if distinct_roman >= 2 and roman_ratio >= 0.25 and eng_ratio < 0.12:
        conf = round(min(0.95, 0.60 + 0.70 * roman_ratio), 4)
        return LanguageDetectionResult(
            language="roman_ur",
            confidence=conf,
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=round(roman_ratio, 4),
            english_hit_ratio=round(eng_ratio, 4),
        )

    if distinct_roman >= 2 and roman_ratio >= 0.15 and eng_ratio >= 0.12:
        conf = round(min(0.90, 0.55 + 0.50 * (roman_ratio + eng_ratio)), 4)
        return LanguageDetectionResult(
            language="MIXED",
            confidence=conf,
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=round(roman_ratio, 4),
            english_hit_ratio=round(eng_ratio, 4),
        )

    if eng_hits >= 1 or (latin_ratio >= 0.85 and roman_hits == 0):
        # High-confidence English when English markers present; moderate when short headline of proper nouns
        conf = round(min(0.99, 0.72 + 0.45 * eng_ratio), 4) if eng_hits >= 1 else 0.70
        return LanguageDetectionResult(
            language="en",
            confidence=conf,
            urdu_script_ratio=round(urdu_ratio, 4),
            roman_urdu_hit_ratio=round(roman_ratio, 4),
            english_hit_ratio=round(eng_ratio, 4),
        )

    return LanguageDetectionResult(
        language="UNKNOWN",
        confidence=0.35,
        urdu_script_ratio=round(urdu_ratio, 4),
        roman_urdu_hit_ratio=round(roman_ratio, 4),
        english_hit_ratio=round(eng_ratio, 4),
    )


def evaluate_language_detector(samples: Iterable[Tuple[str, str]]) -> Dict[str, object]:
    """Evaluate language detector accuracy against a manually checked (text, gold_lang) list."""
    pairs = list(samples)
    if not pairs:
        return {"sample_size": 0, "accuracy": None, "per_language": {}, "errors": []}

    correct = 0
    per_lang: Dict[str, Dict[str, int]] = {}
    errors: List[Dict[str, str]] = []
    for text, gold in pairs:
        pred = detect_language(text).language
        stats = per_lang.setdefault(gold, {"total": 0, "correct": 0})
        stats["total"] += 1
        if pred == gold:
            correct += 1
            stats["correct"] += 1
        else:
            errors.append({"text": text[:140], "gold": gold, "predicted": pred})

    return {
        "sample_size": len(pairs),
        "accuracy": round(correct / len(pairs), 4),
        "per_language": {
            k: {**v, "accuracy": round(v["correct"] / max(v["total"], 1), 4)}
            for k, v in per_lang.items()
        },
        "errors": errors,
    }
