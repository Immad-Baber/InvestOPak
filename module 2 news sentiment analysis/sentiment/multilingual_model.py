"""Multilingual sentiment model wrapper (XLM-RoBERTa) for Urdu / Roman Urdu / Mixed news.

Lazily loaded only when Urdu, Roman Urdu, or Mixed-language articles are present or
explicitly requested. Explicitly surfaces domain limitations for Pakistani financial terms.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import torch

from .lexicon_baseline import SentimentPrediction


class MultilingualSentimentModel:
    """Wrapper around XLM-RoBERTa multilingual 3-class sentiment model."""

    def __init__(
        self,
        model_id: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        model_version: str = "xlm_roberta_multilingual_v1",
        max_length: int = 256,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.model_name = "xlm_roberta_multilingual"
        self.model_version = model_version
        self.max_length = max_length
        self.local_files_only = local_files_only
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None
        self._label_map: Dict[int, str] = {}
        self._load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> None:
        if self.is_loaded:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_id, local_files_only=self.local_files_only
            )
            self._model.to(self.device)
            self._model.eval()
            self._label_map = {}
            for idx, lbl in self._model.config.id2label.items():
                up = str(lbl).strip().upper()
                if "POS" in up or up == "LABEL_2":
                    self._label_map[int(idx)] = "POSITIVE"
                elif "NEG" in up or up == "LABEL_0":
                    self._label_map[int(idx)] = "NEGATIVE"
                else:
                    self._label_map[int(idx)] = "NEUTRAL"
            self._load_error = None
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            raise

    def predict_batch(
        self,
        texts: List[str],
        languages: Optional[List[str]] = None,
        text_coverages: Optional[List[str]] = None,
        batch_size: int = 16,
    ) -> List[SentimentPrediction]:
        if not texts:
            return []
        self.load()
        langs = languages or ["ur"] * len(texts)
        covs = text_coverages or ["HEADLINE_ONLY"] * len(texts)
        ts = datetime.now(timezone.utc).isoformat()
        results: List[SentimentPrediction] = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = [t.strip() for t in texts[start : start + batch_size]]
                chunk_langs = langs[start : start + batch_size]
                chunk_covs = covs[start : start + batch_size]

                enc = self._tokenizer(
                    [c or " " for c in chunk],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                probs_tensor = torch.softmax(self._model(**enc).logits, dim=-1).cpu().tolist()

                for i, prob_row in enumerate(probs_tensor):
                    mapped = {"POSITIVE": 0.0, "NEGATIVE": 0.0, "NEUTRAL": 0.0}
                    for cls_idx, val in enumerate(prob_row):
                        mapped[self._label_map.get(cls_idx, "NEUTRAL")] += float(val)
                    p_pos = round(mapped["POSITIVE"], 6)
                    p_neg = round(mapped["NEGATIVE"], 6)
                    p_neu = round(max(0.0, 1.0 - p_pos - p_neg), 6)
                    probs = {"POSITIVE": p_pos, "NEGATIVE": p_neg, "NEUTRAL": p_neu}
                    label = max(probs, key=probs.get)
                    results.append(
                        SentimentPrediction(
                            sentiment=label,
                            probabilities=probs,
                            confidence=round(probs[label], 6),
                            model_name=self.model_name,
                            model_version=self.model_version,
                            language=chunk_langs[i],
                            text_coverage=chunk_covs[i],
                            inference_timestamp=ts,
                            reliability_limitations=[
                                "General multilingual XLM-RoBERTa was trained on social/general text, not Pakistani financial news; "
                                "Pakistani market terminology in Urdu/Roman Urdu requires domain validation.",
                                *(
                                    ["Headline-only inference."]
                                    if chunk_covs[i] == "HEADLINE_ONLY"
                                    else []
                                ),
                            ],
                        )
                    )
        return results
