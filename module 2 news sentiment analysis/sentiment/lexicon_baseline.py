"""Transparent financial lexicon baseline for PSX news sentiment.

Serves as a fast, deterministic baseline for comparing against pretrained FinBERT
and multilingual / fine-tuned transformer models. Incorporates negation-window
flipping and financial tone words (strictly financial tone, NOT stock-price prediction).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

NEGATION_WORDS = frozenset(
    {"not", "no", "never", "neither", "nor", "without", "fails", "failed", "failing", "unable", "hardly", "barely"}
)

POSITIVE_TERMS = frozenset(
    {
        "profit", "profits", "profitable", "profitability", "surge", "surges", "surged",
        "jump", "jumps", "jumped", "soar", "soars", "soared", "gain", "gains", "gained",
        "rally", "rallies", "rallied", "growth", "grow", "grows", "grew", "expand", "expansion",
        "record", "strong", "stronger", "robust", "bullish", "dividend", "bonus", "payout",
        "outperform", "upgrade", "upgraded", "approval", "approved", "approves", "boost",
        "boosts", "boosted", "recovery", "recovers", "recovered", "rebound", "rebounds",
        "rise", "rises", "rose", "risen", "increase", "increases", "increased", "higher",
        "beat", "beats", "exceeds", "exceeded", "surplus", "inflow", "inflows", "investment",
        "discovery", "discovers", "commissioned", "commissioning", "awarded", "wins", "won",
        "deal", "partnership", "export", "exports", "optimism", "positive", "improves", "improved",
    }
)

NEGATIVE_TERMS = frozenset(
    {
        "loss", "losses", "decline", "declines", "declined", "drop", "drops", "dropped",
        "fall", "falls", "fell", "fallen", "slump", "slumps", "slumped", "plunge", "plunges",
        "plunged", "crash", "crashes", "crashed", "bearish", "default", "defaults", "defaulted",
        "bankruptcy", "insolvency", "shutdown", "closure", "suspend", "suspended", "suspension",
        "deficit", "outflow", "outflows", "penalty", "fine", "fined", "lawsuit", "litigation",
        "probe", "investigation", "fraud", "scandal", "downgrade", "downgraded", "weak",
        "weaker", "weakness", "contraction", "recession", "inflation", "devaluation",
        "shortage", "crisis", "delay", "delayed", "halts", "halted", "halt", "risk", "risks",
        "threat", "pressure", "pressured", "burden", "debt", "cut", "cuts", "slashed", "slash",
        "shrink", "shrinks", "shrank", "negative", "worse", "worsens", "worsened", "strike",
        "protest", "disruption", "impairment", "writedown", "tariff", "surcharge",
    }
)

POSITIVE_BIGRAMS = (
    "profit rises", "profit jumps", "profit surges", "profit grows", "earnings rise",
    "earnings beat", "cash dividend", "bonus shares", "rate cut", "imf approves",
    "gas discovery", "oil discovery", "net profit", "record high", "all time high",
    "sales rise", "sales surge", "exports rise", "credit upgrade", "plant expansion",
)

NEGATIVE_BIGRAMS = (
    "profit falls", "profit drops", "profit declines", "net loss", "operating loss",
    "circular debt", "rate hike", "interest rate hike", "plant shutdown", "gas shortage",
    "power outage", "default risk", "credit downgrade", "sales drop", "sales fall",
    "exports fall", "rupee falls", "rupee weakens", "tax hike", "super tax",
    "production halt", "regulatory penalty", "show cause",
)


@dataclass
class SentimentPrediction:
    sentiment: str                       # POSITIVE, NEGATIVE, NEUTRAL
    probabilities: Dict[str, float]      # {"POSITIVE": p, "NEGATIVE": p, "NEUTRAL": p}, sum == 1.0
    confidence: float
    model_name: str
    model_version: str
    language: str
    text_coverage: str
    inference_timestamp: str
    reliability_limitations: List[str] = field(default_factory=list)
    is_calibrated: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _softmax3(a: float, b: float, c: float) -> Dict[str, float]:
    m = max(a, b, c)
    ea, eb, ec = math.exp(a - m), math.exp(b - m), math.exp(c - m)
    total = ea + eb + ec
    p_pos = round(ea / total, 6)
    p_neg = round(eb / total, 6)
    p_neu = round(max(0.0, 1.0 - p_pos - p_neg), 6)
    return {"POSITIVE": p_pos, "NEGATIVE": p_neg, "NEUTRAL": p_neu}


class LexiconSentimentModel:
    """Rule + financial lexicon baseline with negation handling."""

    def __init__(self, model_version: str = "psx_financial_lexicon_v1") -> None:
        self.model_name = "psx_financial_lexicon_baseline"
        self.model_version = model_version

    def predict_one(
        self,
        text: str,
        language: str = "en",
        text_coverage: str = "HEADLINE_ONLY",
    ) -> SentimentPrediction:
        ts = datetime.now(timezone.utc).isoformat()
        limitations = [
            "Lexicon baseline cannot capture nuanced syntax, sarcasm, or implicit multi-clause financial context."
        ]
        if text_coverage == "HEADLINE_ONLY":
            limitations.append("Headline-only inference: article body absent; sentiment reflects headline tone only.")
        if language != "en":
            limitations.append(f"English lexicon applied to non-English/mixed text ({language}); reliability is limited.")

        low = (text or "").lower()
        tokens = TOKEN_RE.findall(low)
        if not tokens:
            probs = {"POSITIVE": 0.0, "NEGATIVE": 0.0, "NEUTRAL": 1.0}
            return SentimentPrediction(
                sentiment="NEUTRAL",
                probabilities=probs,
                confidence=1.0,
                model_name=self.model_name,
                model_version=self.model_version,
                language=language,
                text_coverage=text_coverage,
                inference_timestamp=ts,
                reliability_limitations=limitations + ["Empty text defaulted to NEUTRAL."],
            )

        pos_score = 0.0
        neg_score = 0.0

        # Bigram overrides (higher precision financial phrases)
        for bg in POSITIVE_BIGRAMS:
            if bg in low:
                pos_score += 1.6
        for bg in NEGATIVE_BIGRAMS:
            if bg in low:
                neg_score += 1.6

        # Unigram scan with 3-token negation window
        for idx, tok in enumerate(tokens):
            window = tokens[max(0, idx - 3) : idx]
            negated = any(w in NEGATION_WORDS for w in window)
            if tok in POSITIVE_TERMS:
                if negated:
                    neg_score += 0.85
                else:
                    pos_score += 0.85
            elif tok in NEGATIVE_TERMS:
                if negated:
                    pos_score += 0.65
                else:
                    neg_score += 0.85

        # Convert scores into calibrated-sum 3-class probabilities
        net = pos_score - neg_score
        intensity = pos_score + neg_score
        if intensity < 0.5:
            logits = (0.0, 0.0, 1.8)
        else:
            pos_logit = 0.9 * pos_score - 0.5 * neg_score
            neg_logit = 0.9 * neg_score - 0.5 * pos_score
            neu_logit = max(0.3, 1.2 - 0.35 * abs(net))
            logits = (pos_logit, neg_logit, neu_logit)

        probs = _softmax3(*logits)
        label = max(probs, key=probs.get)
        return SentimentPrediction(
            sentiment=label,
            probabilities=probs,
            confidence=round(probs[label], 6),
            model_name=self.model_name,
            model_version=self.model_version,
            language=language,
            text_coverage=text_coverage,
            inference_timestamp=ts,
            reliability_limitations=limitations,
        )

    def predict_batch(
        self,
        texts: List[str],
        languages: Optional[List[str]] = None,
        text_coverages: Optional[List[str]] = None,
    ) -> List[SentimentPrediction]:
        langs = languages or ["en"] * len(texts)
        covs = text_coverages or ["HEADLINE_ONLY"] * len(texts)
        return [self.predict_one(t, l, c) for t, l, c in zip(texts, langs, covs)]
