"""Unified Sentiment Inference Engine orchestrating language routing and company-level sentiment."""

from __future__ import annotations

from typing import List, Optional

from config.settings import Module2Settings, get_settings
from entity_linking.company_matcher import CompanyMatch
from .calibration import TemperatureScaler
from .company_sentiment import CompanySentimentAnalyzer, CompanySentimentResult
from .finbert_model import FinBERTModel
from .lexicon_baseline import LexiconSentimentModel, SentimentPrediction
from .multilingual_model import MultilingualSentimentModel


class SentimentInferenceEngine:
    """Routes articles to FinBERT (English), Multilingual XLM-R (Urdu/Mixed), or Lexicon baseline."""

    def __init__(
        self,
        backend: str = "finbert",
        settings: Optional[Module2Settings] = None,
        enable_multilingual_routing: bool = False,
        calibrator: Optional[TemperatureScaler] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.backend = backend
        self.enable_multilingual_routing = enable_multilingual_routing
        self.calibrator = calibrator

        self.finbert = FinBERTModel(
            model_id=self.settings.finbert_model_id,
            model_version=self.settings.finbert_model_version,
            max_length=self.settings.max_seq_length,
        )
        self.lexicon = LexiconSentimentModel(model_version=self.settings.lexicon_model_version)
        self.multilingual = MultilingualSentimentModel(
            model_id=self.settings.multilingual_model_id,
            model_version=self.settings.multilingual_model_version,
            max_length=self.settings.max_seq_length,
        )

    @property
    def active_model_version(self) -> str:
        if self.backend == "finbert":
            return self.finbert.model_version
        if self.backend == "multilingual":
            return self.multilingual.model_version
        return self.lexicon.model_version

    def _apply_calibration(self, preds: List[SentimentPrediction]) -> List[SentimentPrediction]:
        if not self.calibrator or not self.calibrator.is_fitted:
            return preds
        for p in preds:
            p.probabilities = self.calibrator.calibrate(p.probabilities)
            p.sentiment = max(p.probabilities, key=p.probabilities.get)
            p.confidence = round(p.probabilities[p.sentiment], 6)
            p.is_calibrated = True
        return preds

    def predict_batch(
        self,
        texts: List[str],
        languages: Optional[List[str]] = None,
        text_coverages: Optional[List[str]] = None,
        batch_size: Optional[int] = None,
    ) -> List[SentimentPrediction]:
        if not texts:
            return []
        langs = languages or ["en"] * len(texts)
        covs = text_coverages or ["HEADLINE_ONLY"] * len(texts)
        bs = batch_size or (
            self.settings.batch_size_gpu if self.finbert.device == "cuda" else self.settings.batch_size_cpu
        )

        if self.backend == "lexicon":
            preds = self.lexicon.predict_batch(texts, langs, covs)
            return self._apply_calibration(preds)

        if self.backend == "multilingual":
            preds = self.multilingual.predict_batch(texts, langs, covs, batch_size=bs)
            return self._apply_calibration(preds)

        # Default: FinBERT with optional routing of Urdu/Roman-Urdu/Mixed to multilingual model
        if not self.enable_multilingual_routing or all(l == "en" for l in langs):
            preds = self.finbert.predict_batch(texts, langs, covs, batch_size=bs)
            return self._apply_calibration(preds)

        en_idx = [i for i, l in enumerate(langs) if l in ("en", "UNKNOWN")]
        multi_idx = [i for i, l in enumerate(langs) if l not in ("en", "UNKNOWN")]

        out: List[Optional[SentimentPrediction]] = [None] * len(texts)
        if en_idx:
            en_preds = self.finbert.predict_batch(
                [texts[i] for i in en_idx],
                [langs[i] for i in en_idx],
                [covs[i] for i in en_idx],
                batch_size=bs,
            )
            for i, p in zip(en_idx, en_preds):
                out[i] = p

        if multi_idx:
            try:
                m_preds = self.multilingual.predict_batch(
                    [texts[i] for i in multi_idx],
                    [langs[i] for i in multi_idx],
                    [covs[i] for i in multi_idx],
                    batch_size=min(bs, 16),
                )
            except Exception:
                # Transparently disclose fallback if multilingual weights are unavailable offline
                m_preds = self.finbert.predict_batch(
                    [texts[i] for i in multi_idx],
                    [langs[i] for i in multi_idx],
                    [covs[i] for i in multi_idx],
                    batch_size=bs,
                )
                for p in m_preds:
                    p.reliability_limitations.append(
                        "Multilingual model unavailable; fell back to English FinBERT with degraded non-English reliability."
                    )
            for i, p in zip(multi_idx, m_preds):
                out[i] = p

        final = [p for p in out if p is not None]
        return self._apply_calibration(final)

    def predict_company_sentiments(
        self,
        analysis_text: str,
        article_pred: SentimentPrediction,
        companies: List[CompanyMatch],
    ) -> List[CompanySentimentResult]:
        if not companies:
            return []
        analyzer = CompanySentimentAnalyzer(
            predict_fn=lambda windows: self.predict_batch(
                windows,
                languages=[article_pred.language] * len(windows),
                text_coverages=[article_pred.text_coverage] * len(windows),
            )
        )
        return analyzer.analyze_companies(
            analysis_text=analysis_text,
            article_sentiment=article_pred,
            companies=companies,
        )
