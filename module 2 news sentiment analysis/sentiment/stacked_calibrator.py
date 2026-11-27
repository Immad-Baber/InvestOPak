"""Stacked calibrator: re-scores FinBERT using FinBERT + lexicon probabilities.

WHY THIS EXISTS
---------------
Pretrained FinBERT was trained on international (mostly European) financial news.
On the 250 human-labelled PSX articles it reaches 60.4% accuracy, and its errors are
systematic, not random:
  * it is biased towards POSITIVE/NEGATIVE on neutral PSX reporting, and
  * it misses PSX-specific positives (oil/gas discoveries, listings, acquisitions).

A systematic bias can be corrected by a small model that learns, from human labels,
how much to trust each FinBERT class probability and when the PSX lexicon should
override it. We use multinomial logistic regression on 6 numbers per article:

    log P_finbert(POS), log P_finbert(NEG), log P_finbert(NEU),
    P_lexicon(POS),     P_lexicon(NEG),     P_lexicon(NEU)

Only 6 inputs means only 21 learned weights, so it cannot memorise 250 articles.
Repeated 5-fold cross-validation (articles never seen while fitting) gave
about 68% accuracy versus 60.4% for raw FinBERT (see training/train_stacked_calibrator.py).

The output probabilities are also calibrated (logistic regression is fitted with
log-loss), so this REPLACES temperature scaling when it is active.

No external API is used: FinBERT, the lexicon and this model all run locally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# Fixed class order used everywhere in this file. Do not reorder.
CLASSES: List[str] = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
_EPS = 1e-6  # avoids log(0) when FinBERT outputs an exact 0 probability


def build_features(
    finbert_probs: Sequence[Dict[str, float]],
    lexicon_probs: Sequence[Dict[str, float]],
) -> np.ndarray:
    """Turn per-article probability dicts into the 6-column feature matrix.

    FinBERT probabilities go through log() because logistic regression is linear in
    its inputs, and FinBERT's softmax is linear in log space; this lets the model
    learn a per-class bias shift (the main correction FinBERT needs on PSX news).
    """
    if len(finbert_probs) != len(lexicon_probs):
        raise ValueError("finbert_probs and lexicon_probs must have the same length")
    rows = []
    for fb, lx in zip(finbert_probs, lexicon_probs):
        fb_vec = [np.log(max(float(fb.get(c, 0.0)), _EPS)) for c in CLASSES]
        lx_vec = [float(lx.get(c, 0.0)) for c in CLASSES]
        rows.append(fb_vec + lx_vec)
    return np.asarray(rows, dtype=float)


class StackedSentimentCalibrator:
    """Thin, deterministic wrapper around sklearn LogisticRegression."""

    def __init__(self, C: float = 1.0, random_state: int = 42) -> None:
        self.C = C
        self.random_state = random_state
        self.model = None  # set by fit() or load()

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "StackedSentimentCalibrator":
        from sklearn.linear_model import LogisticRegression

        y_arr = np.asarray(y)
        missing = set(CLASSES) - set(y_arr)
        if missing:
            raise ValueError(f"Training labels are missing classes: {sorted(missing)}")
        # lbfgs is deterministic for a fixed input, so same labels -> same model.
        self.model = LogisticRegression(
            C=self.C, max_iter=2000, random_state=self.random_state
        ).fit(X, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> List[Dict[str, float]]:
        if not self.is_fitted:
            raise RuntimeError("StackedSentimentCalibrator is not fitted")
        raw = self.model.predict_proba(X)
        # sklearn orders columns alphabetically; map them back to CLASSES order.
        col = {c: i for i, c in enumerate(self.model.classes_)}
        out = []
        for row in raw:
            probs = {c: round(float(row[col[c]]), 6) for c in CLASSES}
            out.append(probs)
        return out

    def predict(self, X: np.ndarray) -> List[str]:
        return [max(p, key=p.get) for p in self.predict_proba(X)]

    # ---- persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        import joblib

        if not self.is_fitted:
            raise RuntimeError("Refusing to save an unfitted calibrator")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"C": self.C, "random_state": self.random_state, "model": self.model}, path)

    @classmethod
    def load(cls, path: Path) -> Optional["StackedSentimentCalibrator"]:
        """Return a fitted calibrator, or None if the file does not exist yet."""
        path = Path(path)
        if not path.exists():
            return None
        import joblib

        blob = joblib.load(path)
        obj = cls(C=blob["C"], random_state=blob["random_state"])
        obj.model = blob["model"]
        return obj
