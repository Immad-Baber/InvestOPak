"""Load the activated target-specific sentiment model (training/finetune_finbert_psx.py), if any.

Returns None when no model is activated, so callers fall back to article-level FinBERT scores and
say so in their output (never silently mixing the two)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np

CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
DIRNAME = "finbert_psx_target_v2"


class TargetSentimentModel:
    def __init__(self, model_dir: Path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.model_dir = Path(model_dir)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        self.version = (self.model_dir / "ACTIVE").read_text(encoding="utf-8").strip() or DIRNAME

    @classmethod
    def load_active(cls, models_dir: Path) -> Optional["TargetSentimentModel"]:
        d = Path(models_dir) / DIRNAME
        return cls(d) if (d / "ACTIVE").exists() else None

    def predict_proba(self, targets: List[str], texts: List[str], batch_size: int = 32) -> np.ndarray:
        from training.finetune_finbert_psx import predict_proba
        return predict_proba(self.model, self.tok, list(targets), list(texts), batch_size)

    def score(self, targets: List[str], texts: List[str]) -> np.ndarray:
        """Continuous sentiment in [-1, 1] = P(positive) - P(negative)."""
        p = self.predict_proba(targets, texts)
        return p[:, 0] - p[:, 1]
