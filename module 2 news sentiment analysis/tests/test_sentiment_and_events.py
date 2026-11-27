"""Tests for sentiment outputs, probability sums, company-specific opposing sentiment, and event detection."""

from __future__ import annotations

import pytest

from entity_linking.relevance_classifier import RelevanceClassifier
from events.event_classifier import FinancialEventClassifier, evaluate_event_classifier
from sentiment.inference import SentimentInferenceEngine
from sentiment.lexicon_baseline import LexiconSentimentModel


def _finbert_weights_cached() -> bool:
    """True if ProsusAI/finbert is already downloaded (tests must not need internet)."""
    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained("ProsusAI/finbert", local_files_only=True)
        return True
    except Exception:
        return False


requires_finbert = pytest.mark.skipif(
    not _finbert_weights_cached(),
    reason="ProsusAI/finbert weights not downloaded yet: run the pipeline once with internet",
)



@requires_finbert
def test_lexicon_and_finbert_labels_and_probability_sums():
    lex = LexiconSentimentModel()
    p_pos = lex.predict_one("OGDC net profit surges 30% to record high, declares cash dividend")
    p_neg = lex.predict_one("Company suffers heavy net loss and plant shutdown amid default risk")
    p_neu = lex.predict_one("Board of directors meeting scheduled for October 28 in Karachi")

    assert p_pos.sentiment == "POSITIVE"
    assert p_neg.sentiment == "NEGATIVE"
    assert p_neu.sentiment == "NEUTRAL"
    for p in (p_pos, p_neg, p_neu):
        assert set(p.probabilities.keys()) == {"POSITIVE", "NEGATIVE", "NEUTRAL"}
        assert abs(sum(p.probabilities.values()) - 1.0) < 1e-4

    # Real FinBERT check. This tests the RAW model, so the stacked calibrator is switched off;
    # otherwise the result would depend on whether a trained calibrator file exists.
    engine = SentimentInferenceEngine(backend="finbert", use_stacked_calibrator=False)
    fb_preds = engine.predict_batch([
        "Habib Bank Limited net profit rises 28% YoY to Rs 57 billion",
        "Maple Leaf Cement earnings plunge 45% due to sharp decline in local demand and soaring costs",
        "Systems Limited board of directors to meet on Friday to consider quarterly accounts",
    ])
    assert fb_preds[0].sentiment == "POSITIVE"
    assert fb_preds[1].sentiment == "NEGATIVE"
    assert fb_preds[2].sentiment == "NEUTRAL"
    for p in fb_preds:
        assert abs(sum(p.probabilities.values()) - 1.0) < 1e-4


@requires_finbert
def test_company_specific_opposing_sentiment_in_same_article():
    text = (
        "Higher international crude oil prices boosted OGDC quarterly earnings by 25%, "
        "while soaring fuel and energy costs caused Lucky Cement net profit to fall sharply."
    )
    rel = RelevanceClassifier().link_and_classify(headline=text)
    engine = SentimentInferenceEngine(backend="finbert", use_stacked_calibrator=False)
    art_pred = engine.predict_batch([text])[0]
    comp_sents = engine.predict_company_sentiments(text, art_pred, rel.companies)

    by_t = {c.ticker: c for c in comp_sents}
    assert "OGDC" in by_t and "LUCK" in by_t
    assert by_t["OGDC"].is_company_specific_window is True
    assert by_t["LUCK"].is_company_specific_window is True
    assert by_t["OGDC"].sentiment == "POSITIVE"
    assert by_t["LUCK"].sentiment == "NEGATIVE"


def test_multilabel_event_detection_and_separate_evaluation():
    clf = FinancialEventClassifier()
    r1 = clf.classify("OGDC net profit jumps 25% in 1QFY26 and board announces Rs 3.00 cash dividend")
    assert "PROFIT_INCREASE" in r1.event_types
    assert "DIVIDEND_ANNOUNCEMENT" in r1.event_types
    assert "EARNINGS_ANNOUNCEMENT" in r1.event_types

    r2 = clf.classify("SBP cuts key policy rate by 150 bps in Monetary Policy Committee meeting")
    assert "INTEREST_RATE_MONETARY_POLICY" in r2.event_types

    r3 = clf.classify("SECP imposes regulatory penalty after court dismisses litigation stay")
    assert "REGULATORY_DEVELOPMENT" in r3.event_types
    assert "LITIGATION_LEGAL_RISK" in r3.event_types

    ev_eval = evaluate_event_classifier([
        ("HBL declares Rs 4 interim cash dividend", {"DIVIDEND_ANNOUNCEMENT"}),
        ("SBP hikes interest rate by 100 bps", {"INTEREST_RATE_MONETARY_POLICY"}),
        ("Company appoints new CEO following board reshuffle", {"MANAGEMENT_CHANGE"}),
    ])
    assert ev_eval["micro_f1"] >= 0.9
