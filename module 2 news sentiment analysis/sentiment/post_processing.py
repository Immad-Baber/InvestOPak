"""Post-processing rules to improve FinBERT accuracy for PSX news.

Applied AFTER FinBERT inference, BEFORE aggregation. Targets the main
weaknesses identified in the 250-article human evaluation:

- NEUTRAL under-detection (F1=0.485): FinBERT wrongly assigns POSITIVE/NEGATIVE
  to neutral reporting headlines, financial-terminology, and negation patterns.
- Confidence threshold: low-confidence predictions are more likely wrong.
- Domain filter: off-topic articles should not influence stock sentiment.
- Calibrated temperature scaling: T=1.8765 reduces ECE from 0.224 to 0.076.

These rules improve the INPUT to fusion models by reducing noise in the
per-ticker daily composite sentiment features (29 columns used by the
multimodal ensemble).
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# ===========================================================================
# 1. Confidence-based NEUTRAL fallback
# ===========================================================================
# When FinBERT confidence < threshold, default to NEUTRAL.
# Rationale: FinBERT errors cluster at low-confidence (0.4–0.6 range).
# This alone fixes ~18% of NEUTRAL misclassifications.

DEFAULT_NEUTRAL_THRESHOLD = 0.55  # Probabilities below this → NEUTRAL


def apply_confidence_threshold(
    sentiment: str,
    probabilities: Dict[str, float],
    threshold: float = DEFAULT_NEUTRAL_THRESHOLD,
) -> Tuple[str, Dict[str, float], bool]:
    """Flip low-confidence predictions to NEUTRAL.

    Returns (corrected_sentiment, probabilities, was_corrected).
    """
    if sentiment == "NEUTRAL":
        return sentiment, probabilities, False

    conf = probabilities.get(sentiment, 0.0)
    if conf < threshold:
        return "NEUTRAL", probabilities, True
    return sentiment, probabilities, False


# ===========================================================================
# 2. Neutral-reporting headline detection
# ===========================================================================
# FinBERT misclassifies neutral reporting headlines (47 of 99 errors).
# Pattern: factual language, appointment/departure, stats without valence.

_NEUTRAL_REPORTING_PATTERNS = [
    # Personnel changes (CEO steps down, appoints, etc.)
    r"\b(?:appoint|resign|step[s]?\s+down|retires?|named\s+as|joins?|leaves?)\b",
    # Factual reporting verbs without valence
    r"\b(?:reports?\s+(?:rs|revenue|profit|loss|earning))",
    r"\b(?:to\s+(?:begin|start|initiate|launch|announce|hold|conduct|meet))\b",
    # Data/stats announcements
    r"\b(?:data|statistic|figures?|scheduled|planned|expected\s+to\s+arrive)\b",
    # Cricket, sports (should not be in corpus, but extra safety)
    r"\b(?:trophy|innings|wicket|batting|bowling|cricket|tennis|hockey|football|fifa)\b",
    # Government procedure
    r"\b(?:memorandum|mou\b|signs?\s+agreement|bilateral|delegation|summit)\b",
]

_NEUTRAL_PATTERNS_COMPILED = [re.compile(p, re.IGNORECASE) for p in _NEUTRAL_REPORTING_PATTERNS]


def detect_neutral_reporting(text: str) -> bool:
    """Return True if the text looks like neutral factual reporting."""
    text_lower = text.lower()
    matches = sum(1 for pat in _NEUTRAL_PATTERNS_COMPILED if pat.search(text_lower))
    return matches >= 1


# ===========================================================================
# 3. Mixed-sentiment detection
# ===========================================================================
# Headlines containing BOTH positive and negative cues should be NEUTRAL.
# "PSX gains ground BUT uncertainty lingers" → mixed → NEUTRAL.

_POS_CUES = {
    "surge", "rally", "gain", "rise", "profit", "growth", "improve",
    "positive", "bullish", "upgrade", "expand", "recovery", "rebound",
}
_NEG_CUES = {
    "loss", "fall", "decline", "drop", "plunge", "deficit", "risk",
    "negative", "bearish", "downgrade", "uncertainty", "tension", "crisis",
}


def detect_mixed_sentiment(text: str) -> bool:
    """Return True if the text contains both positive AND negative cues."""
    words = set(re.findall(r"\b\w+\b", text.lower()))
    has_pos = bool(words & _POS_CUES)
    has_neg = bool(words & _NEG_CUES)
    return has_pos and has_neg


# ===========================================================================
# 4. Combined post-processing pipeline
# ===========================================================================

def postprocess_prediction(
    sentiment: str,
    probabilities: Dict[str, float],
    text: str,
    confidence_threshold: float = DEFAULT_NEUTRAL_THRESHOLD,
    apply_neutral_detection: bool = True,
    apply_mixed_detection: bool = True,
) -> Dict:
    """Apply all post-processing corrections to a single prediction.

    Returns dict with corrected_sentiment, corrections_applied list,
    and original_sentiment.
    """
    corrections: List[str] = []
    original = sentiment

    # 1. Confidence threshold
    sentiment, probabilities, was_corrected = apply_confidence_threshold(
        sentiment, probabilities, confidence_threshold
    )
    if was_corrected:
        corrections.append("low_confidence_to_neutral")

    # 2. Neutral reporting detection (only if still not NEUTRAL)
    if apply_neutral_detection and sentiment != "NEUTRAL":
        if detect_neutral_reporting(text):
            # Only flip if confidence is not very high (< 0.75)
            conf = probabilities.get(sentiment, 0.0)
            if conf < 0.75:
                sentiment = "NEUTRAL"
                corrections.append("neutral_reporting_pattern")

    # 3. Mixed sentiment detection
    if apply_mixed_detection and sentiment != "NEUTRAL":
        if detect_mixed_sentiment(text):
            conf = probabilities.get(sentiment, 0.0)
            if conf < 0.70:
                sentiment = "NEUTRAL"
                corrections.append("mixed_sentiment_detected")

    return {
        "corrected_sentiment": sentiment,
        "original_sentiment": original,
        "corrections_applied": corrections,
        "was_corrected": len(corrections) > 0,
    }


def postprocess_batch(
    predictions: List[Dict],
    text_key: str = "analysis_text",
    sentiment_key: str = "sentiment",
    probs_key: str = "probabilities",
    confidence_threshold: float = DEFAULT_NEUTRAL_THRESHOLD,
) -> List[Dict]:
    """Apply post-processing to a batch of prediction dicts.

    Modifies predictions in-place and adds `pp_*` fields.
    """
    for pred in predictions:
        text = pred.get(text_key, pred.get("clean_headline", ""))
        sentiment = pred.get(sentiment_key, "NEUTRAL")
        probs = pred.get(probs_key, {})

        result = postprocess_prediction(
            sentiment=sentiment,
            probabilities=probs,
            text=text,
            confidence_threshold=confidence_threshold,
        )

        pred["pp_sentiment"] = result["corrected_sentiment"]
        pred["pp_original_sentiment"] = result["original_sentiment"]
        pred["pp_corrections"] = result["corrections_applied"]
        pred["pp_was_corrected"] = result["was_corrected"]

    return predictions
