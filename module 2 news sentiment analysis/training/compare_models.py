"""Side-by-side comparison of Lexicon Baseline vs Pretrained FinBERT (vs Fine-tuned if available)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from evaluation.metrics import compute_cross_model_agreement, evaluate_sentiment_predictions
from sentiment.finbert_model import FinBERTModel
from sentiment.lexicon_baseline import LexiconSentimentModel


def compare_sentiment_models(
    texts: Sequence[str],
    dataset_name: str,
    gold_labels: Optional[Sequence[str]] = None,
    is_human_verified: bool = False,
    finbert_model: Optional[FinBERTModel] = None,
    lexicon_model: Optional[LexiconSentimentModel] = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Compare Lexicon Baseline and Pretrained FinBERT on the exact same text slice."""
    lex = lexicon_model or LexiconSentimentModel()
    fb = finbert_model or FinBERTModel()

    txt_list = list(texts)
    lex_preds = lex.predict_batch(txt_list)
    fb_preds = fb.predict_batch(txt_list, batch_size=batch_size)

    result: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "sample_size": len(txt_list),
        "is_human_verified_ground_truth": bool(gold_labels is not None and is_human_verified),
        "cross_model_agreement": compute_cross_model_agreement(
            preds_a=[p.sentiment for p in fb_preds],
            preds_b=[p.sentiment for p in lex_preds],
            model_a_name=fb.model_version,
            model_b_name=lex.model_version,
            dataset_name=dataset_name,
        ),
    }

    if gold_labels is not None:
        result["models"] = {
            lex.model_version: evaluate_sentiment_predictions(
                y_true=gold_labels,
                y_pred=[p.sentiment for p in lex_preds],
                probs_list=[p.probabilities for p in lex_preds],
                dataset_name=dataset_name,
                is_human_verified=is_human_verified,
            ),
            fb.model_version: evaluate_sentiment_predictions(
                y_true=gold_labels,
                y_pred=[p.sentiment for p in fb_preds],
                probs_list=[p.probabilities for p in fb_preds],
                dataset_name=dataset_name,
                is_human_verified=is_human_verified,
            ),
        }
    else:
        result["models"] = {
            lex.model_version: {
                "note": "No human-verified ground truth provided; only distribution & confidence reported.",
                "mean_confidence": round(sum(p.confidence for p in lex_preds) / max(len(lex_preds), 1), 4),
            },
            fb.model_version: {
                "note": "No human-verified ground truth provided; only distribution & confidence reported.",
                "mean_confidence": round(sum(p.confidence for p in fb_preds) / max(len(fb_preds), 1), 4),
            },
        }
    return result
