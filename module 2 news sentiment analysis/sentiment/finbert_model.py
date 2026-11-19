"""Pretrained ProsusAI/finbert financial sentiment wrapper with CPU/GPU batching.

Features:
- Automatic GPU detection with clean CPU fallback.
- Exact 3-class output (`POSITIVE`, `NEGATIVE`, `NEUTRAL`) with probabilities summing to 1.0.
- Long-article head+tail truncation strategy for FULL_TEXT news so headline + closing context
  are preserved within BERT's 512-token limit.
- Explicit reliability limitation disclosures (e.g., non-English language warning, headline-only flag).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import torch

from .lexicon_baseline import SentimentPrediction


class FinBERTModel:
    """Wrapper around ProsusAI/finbert (or a fine-tuned local checkpoint)."""

    def __init__(
        self,
        model_id: str = "ProsusAI/finbert",
        model_version: str = "finbert_prosusai_v1",
        max_length: int = 256,
        device: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.model_name = "finbert_baseline" if model_id == "ProsusAI/finbert" else f"finbert:{model_id}"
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
                if "POS" in up:
                    self._label_map[int(idx)] = "POSITIVE"
                elif "NEG" in up:
                    self._label_map[int(idx)] = "NEGATIVE"
                else:
                    self._label_map[int(idx)] = "NEUTRAL"
            self._load_error = None
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            raise

    @staticmethod
    def _prepare_text(text: str) -> str:
        s = (text or "").strip()
        if not s:
            return ""
        # Preserve head (headline + lead) and tail (concluding outcome) for very long articles
        words = s.split()
        if len(words) > 220:
            return " ".join(words[:160] + ["..."] + words[-55:])
        return s

    @staticmethod
    def _normalize_probs(raw: Dict[str, float]) -> Dict[str, float]:
        p_pos = round(float(raw.get("POSITIVE", 0.0)), 6)
        p_neg = round(float(raw.get("NEGATIVE", 0.0)), 6)
        p_neu = round(max(0.0, 1.0 - p_pos - p_neg), 6)
        # Re-normalize tiny rounding drift
        total = p_pos + p_neg + p_neu
        if total > 0 and abs(total - 1.0) > 1e-5:
            p_pos = round(p_pos / total, 6)
            p_neg = round(p_neg / total, 6)
            p_neu = round(max(0.0, 1.0 - p_pos - p_neg), 6)
        return {"POSITIVE": p_pos, "NEGATIVE": p_neg, "NEUTRAL": p_neu}

    def predict_batch(
        self,
        texts: List[str],
        languages: Optional[List[str]] = None,
        text_coverages: Optional[List[str]] = None,
        batch_size: int = 32,
        temperature: float = 1.0,
    ) -> List[SentimentPrediction]:
        if not texts:
            return []
        self.load()

        langs = languages or ["en"] * len(texts)
        covs = text_coverages or ["HEADLINE_ONLY"] * len(texts)
        ts = datetime.now(timezone.utc).isoformat()
        results: List[SentimentPrediction] = []

        prepared = [self._prepare_text(t) for t in texts]

        # Length-bucketed sorting minimizes padding overhead on CPU/GPU while restoring exact original order
        order = sorted(range(len(prepared)), key=lambda idx: len(prepared[idx]))
        probs_by_orig_idx: Dict[int, Dict[str, float]] = {}

        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch_orig_indices = order[start : start + batch_size]
                non_empty_indices = [idx for idx in batch_orig_indices if prepared[idx]]
                if not non_empty_indices:
                    continue

                valid_texts = [prepared[idx] for idx in non_empty_indices]
                enc = self._tokenizer(
                    valid_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self._model(**enc).logits
                if temperature and temperature != 1.0:
                    logits = logits / float(temperature)
                probs_tensor = torch.softmax(logits, dim=-1).cpu().tolist()

                for orig_idx, prob_row in zip(non_empty_indices, probs_tensor):
                    mapped: Dict[str, float] = {"POSITIVE": 0.0, "NEGATIVE": 0.0, "NEUTRAL": 0.0}
                    for cls_idx, prob_val in enumerate(prob_row):
                        cls_name = self._label_map.get(cls_idx, "NEUTRAL")
                        mapped[cls_name] += float(prob_val)
                    probs_by_orig_idx[orig_idx] = self._normalize_probs(mapped)

        for i in range(len(prepared)):
            lang = langs[i]
            cov = covs[i]
            limitations: List[str] = []
            if cov == "HEADLINE_ONLY":
                limitations.append(
                    "Headline-only inference: full article text unavailable; reflects headline tone only."
                )
            if lang != "en":
                limitations.append(
                    f"English FinBERT applied to `{lang}` text; reliability is degraded for Urdu/Roman Urdu."
                )
            limitations.append(
                "FinBERT was pretrained on international financial news; Pakistani PSX-specific jargon "
                "(e.g., circular debt, super tax, NEPRA tariff) may require domain fine-tuning once verified labels exist."
            )

            if i not in probs_by_orig_idx:
                probs = {"POSITIVE": 0.0, "NEGATIVE": 0.0, "NEUTRAL": 1.0}
                limitations.append("Empty input defaulted to NEUTRAL.")
            else:
                probs = probs_by_orig_idx[i]

            label = max(probs, key=probs.get)
            results.append(
                SentimentPrediction(
                    sentiment=label,
                    probabilities=probs,
                    confidence=round(probs[label], 6),
                    model_name=self.model_name,
                    model_version=self.model_version,
                    language=lang,
                    text_coverage=cov,
                    inference_timestamp=ts,
                    reliability_limitations=limitations,
                    is_calibrated=(temperature != 1.0),
                )
            )

        return results

    def predict_one(
        self,
        text: str,
        language: str = "en",
        text_coverage: str = "HEADLINE_ONLY",
        temperature: float = 1.0,
    ) -> SentimentPrediction:
        return self.predict_batch(
            [text], languages=[language], text_coverages=[text_coverage], batch_size=1, temperature=temperature
        )[0]
