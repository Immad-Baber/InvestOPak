"""Contextual relevance classifier for PSX company-article pairs.

Provides:
1. `RelevanceClassifier`: transparent feature-based scoring wrapper over `PSXCompanyMatcher`
   that refines PRIMARY / SECONDARY / INCIDENTAL relevance using mention density, lead-paragraph
   position, and multi-company concentration.
2. `SupervisedRelevanceClassifier`: optional scikit-learn TF-IDF + LogisticRegression classifier
   that is ONLY trained when sufficient human-verified relevance labels exist (never auto-fitted
   on synthetic or unverified labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .company_matcher import CompanyMatch, EntityLinkResult, PSXCompanyMatcher


class RelevanceClassifier:
    """Contextual relevance refinement for company-article associations."""

    def __init__(self, matcher: Optional[PSXCompanyMatcher] = None) -> None:
        self.matcher = matcher or PSXCompanyMatcher()

    def link_and_classify(
        self,
        headline: str,
        body: str = "",
        existing_tickers: Optional[List[str]] = None,
    ) -> EntityLinkResult:
        result = self.matcher.match_article(headline=headline, body=body, existing_tickers=existing_tickers)
        if not result.companies:
            return result

        # Contextual refinement for multi-company articles:
        # If >= 4 companies appear in a market-roundup article, only headline subjects stay PRIMARY;
        # body-only single mentions are downgraded to INCIDENTAL so market recaps don't distort company sentiment.
        n_companies = len(result.companies)
        total_mentions = sum(c.mention_count for c in result.companies) or 1
        refined: List[CompanyMatch] = []
        for cm in result.companies:
            mention_share = cm.mention_count / total_mentions
            relevance = cm.relevance
            conf = cm.confidence

            if n_companies >= 4 and not cm.in_headline:
                if cm.mention_count == 1 and mention_share < 0.20:
                    relevance = "INCIDENTAL"
                    conf = round(min(conf, 0.72), 4)
                else:
                    relevance = "SECONDARY"
            elif n_companies == 1 and cm.in_headline:
                relevance = "PRIMARY"
                conf = round(min(0.99, max(conf, 0.90)), 4)

            refined.append(
                CompanyMatch(
                    ticker=cm.ticker,
                    company_name=cm.company_name,
                    sector=cm.sector,
                    relevance=relevance,
                    confidence=conf,
                    match_type=cm.match_type,
                    matched_text=cm.matched_text,
                    evidence_span=cm.evidence_span,
                    in_headline=cm.in_headline,
                    mention_count=cm.mention_count,
                )
            )

        tier_order = {"PRIMARY": 0, "SECONDARY": 1, "INCIDENTAL": 2}
        refined.sort(key=lambda c: (tier_order[c.relevance], -c.confidence, -c.mention_count, c.ticker))
        result.companies = refined
        return result


@dataclass
class RelevanceTrainingStatus:
    trained: bool
    reason: str
    sample_count: int = 0
    macro_f1: Optional[float] = None


class SupervisedRelevanceClassifier:
    """Conditional supervised relevance classifier — activates ONLY if verified labels justify it."""

    MIN_SAMPLES = 200

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.status = RelevanceTrainingStatus(
            trained=False,
            reason="Not trained: requires >= 200 human-verified (article, ticker, relevance) labels.",
        )

    def fit_if_justified(
        self,
        texts: List[str],
        labels: List[str],
        is_human_verified: bool = False,
    ) -> RelevanceTrainingStatus:
        if not is_human_verified:
            self.status = RelevanceTrainingStatus(
                trained=False,
                reason="Blocked: labels are not marked human-verified.",
                sample_count=len(texts),
            )
            return self.status

        if len(texts) < self.MIN_SAMPLES or len(set(labels)) < 2:
            self.status = RelevanceTrainingStatus(
                trained=False,
                reason=f"Blocked: insufficient verified labels ({len(texts)} < {self.MIN_SAMPLES}) or < 2 classes.",
                sample_count=len(texts),
            )
            return self.status

        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import f1_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline

        X_tr, X_val, y_tr, y_val = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
            ]
        )
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_val)
        mf1 = float(f1_score(y_val, preds, average="macro"))
        self.pipeline = pipe
        self.status = RelevanceTrainingStatus(
            trained=True,
            reason="Trained and validated on human-verified relevance labels.",
            sample_count=len(texts),
            macro_f1=round(mf1, 4),
        )
        return self.status
