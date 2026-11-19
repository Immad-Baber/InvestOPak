"""Company-specific sentiment analysis for multi-company PSX news articles.

An article can be positive for one company and negative for another (e.g., an oil
price surge may boost OGDC while raising fuel costs for Lucky Cement).

This module:
1. Extracts sentence/clause-level context windows mentioning each specific company.
2. Evaluates company-specific sentiment strictly on each company's targeted window
   when distinct clauses exist.
3. Explicitly flags `is_uncertain=True` (and `sentiment="UNCERTAIN"`) when contrasting
   clauses exist in a short headline without unambiguous company attribution — never
   blindly assigning the same article-level sentiment to all mentioned tickers.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from entity_linking.company_matcher import CompanyMatch
from .lexicon_baseline import SentimentPrediction

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
CONTRAST_CLAUSE_RE = re.compile(r"\b(?:while|whereas|but|however|although|though|yet|amid|despite)\b", re.IGNORECASE)


@dataclass
class CompanySentimentResult:
    ticker: str
    company_name: str
    sector: str
    relevance: str
    relevance_confidence: float
    sentiment: str                       # POSITIVE, NEGATIVE, NEUTRAL, or UNCERTAIN
    probabilities: Dict[str, float]
    confidence: float
    is_company_specific_window: bool
    is_uncertain: bool
    context_excerpt: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CompanySentimentAnalyzer:
    """Computes targeted company-specific sentiment rather than blindly copying article tone."""

    def __init__(self, predict_fn: Callable[[List[str]], List[SentimentPrediction]]) -> None:
        """`predict_fn` takes a list of text windows and returns SentimentPredictions."""
        self.predict_fn = predict_fn

    @staticmethod
    def _extract_company_context(text: str, company: CompanyMatch) -> Optional[str]:
        """Extract clauses or sentences specifically mentioning the target company."""
        if not text:
            return None

        needles = [company.matched_text.lower(), company.ticker.lower()]
        if company.company_name:
            first_two = " ".join(company.company_name.lower().split()[:2])
            if len(first_two) >= 5:
                needles.append(first_two)
        needles = [n for n in needles if n and len(n) >= 2]

        # 1. Split by sentence, then split contrasting clauses inside multi-company sentences
        sentences = SENTENCE_SPLIT_RE.split(text)
        matched_segments: List[str] = []

        for sent in sentences:
            sent_low = sent.lower()
            if not any(n in sent_low for n in needles):
                continue
            # If sentence has contrast conjunction ("while", "whereas", "but"), isolate the company's clause
            clauses = CONTRAST_CLAUSE_RE.split(sent)
            if len(clauses) > 1:
                clause_hits = [c.strip(" ,;:-") for c in clauses if any(n in c.lower() for n in needles)]
                if clause_hits:
                    matched_segments.extend(clause_hits)
                    continue
            matched_segments.append(sent.strip())

        if not matched_segments:
            return None
        return ". ".join(matched_segments[:3]).strip()

    def analyze_companies(
        self,
        analysis_text: str,
        article_sentiment: SentimentPrediction,
        companies: List[CompanyMatch],
    ) -> List[CompanySentimentResult]:
        if not companies:
            return []

        # Single-company article: article sentiment applies directly unless company is merely INCIDENTAL
        if len(companies) == 1:
            cm = companies[0]
            excerpt = self._extract_company_context(analysis_text, cm) or analysis_text[:220]
            if cm.relevance == "INCIDENTAL":
                return [
                    CompanySentimentResult(
                        ticker=cm.ticker,
                        company_name=cm.company_name,
                        sector=cm.sector,
                        relevance=cm.relevance,
                        relevance_confidence=cm.confidence,
                        sentiment="UNCERTAIN",
                        probabilities=article_sentiment.probabilities,
                        confidence=round(article_sentiment.confidence * 0.5, 6),
                        is_company_specific_window=False,
                        is_uncertain=True,
                        context_excerpt=excerpt[:240],
                        notes=["Incidental mention only; direct company sentiment impact is uncertain."],
                    )
                ]
            return [
                CompanySentimentResult(
                    ticker=cm.ticker,
                    company_name=cm.company_name,
                    sector=cm.sector,
                    relevance=cm.relevance,
                    relevance_confidence=cm.confidence,
                    sentiment=article_sentiment.sentiment,
                    probabilities=article_sentiment.probabilities,
                    confidence=article_sentiment.confidence,
                    is_company_specific_window=False,
                    is_uncertain=False,
                    context_excerpt=excerpt[:240],
                    notes=["Single-company article: company sentiment aligned with article financial tone."],
                )
            ]

        # Multi-company article: extract targeted context windows per ticker
        windows: List[str] = []
        window_indices: List[int] = []
        extracted_map: Dict[int, Optional[str]] = {}

        for idx, cm in enumerate(companies):
            ctx = self._extract_company_context(analysis_text, cm)
            extracted_map[idx] = ctx
            # Only run separate inference if the window is distinct from full text and meaningful
            if ctx and len(ctx) >= 12 and ctx.strip().lower() != analysis_text.strip().lower():
                windows.append(ctx)
                window_indices.append(idx)

        window_preds: Dict[int, SentimentPrediction] = {}
        if windows:
            preds = self.predict_fn(windows)
            for idx, pred in zip(window_indices, preds):
                window_preds[idx] = pred

        has_contrast = bool(CONTRAST_CLAUSE_RE.search(analysis_text))
        results: List[CompanySentimentResult] = []
        for idx, cm in enumerate(companies):
            ctx = extracted_map[idx]
            if idx in window_preds:
                pred = window_preds[idx]
                results.append(
                    CompanySentimentResult(
                        ticker=cm.ticker,
                        company_name=cm.company_name,
                        sector=cm.sector,
                        relevance=cm.relevance,
                        relevance_confidence=cm.confidence,
                        sentiment=pred.sentiment,
                        probabilities=pred.probabilities,
                        confidence=pred.confidence,
                        is_company_specific_window=True,
                        is_uncertain=False,
                        context_excerpt=(ctx or "")[:240],
                        notes=["Company-specific sentiment derived from isolated company clause/sentence window."],
                    )
                )
            else:
                # Could not isolate distinct clause in a multi-company article
                is_uncertain = has_contrast or cm.relevance == "INCIDENTAL"
                results.append(
                    CompanySentimentResult(
                        ticker=cm.ticker,
                        company_name=cm.company_name,
                        sector=cm.sector,
                        relevance=cm.relevance,
                        relevance_confidence=cm.confidence,
                        sentiment="UNCERTAIN" if is_uncertain else article_sentiment.sentiment,
                        probabilities=article_sentiment.probabilities,
                        confidence=round(
                            article_sentiment.confidence * (0.5 if is_uncertain else 0.85), 6
                        ),
                        is_company_specific_window=False,
                        is_uncertain=is_uncertain,
                        context_excerpt=(ctx or cm.evidence_span or analysis_text)[:240],
                        notes=[
                            "Multi-company article with contrasting/ambiguous attribution; marked UNCERTAIN rather than fabricating company-specific polarity."
                            if is_uncertain
                            else "Multi-company co-mention in shared clause; assigned shared clause tone with discounted confidence."
                        ],
                    )
                )
        return results
