"""Probability calibration (Temperature Scaling) and calibration quality metrics (ECE, Brier)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

CLASSES = ("POSITIVE", "NEGATIVE", "NEUTRAL")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def compute_ece(
    y_true: Sequence[str],
    probs_list: Sequence[Dict[str, float]],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) for 3-class sentiment probabilities."""
    if not y_true or len(y_true) != len(probs_list):
        return float("nan")
    confidences = []
    correctness = []
    for yt, p in zip(y_true, probs_list):
        pred = max(CLASSES, key=lambda c: p.get(c, 0.0))
        confidences.append(float(p.get(pred, 0.0)))
        correctness.append(1.0 if pred == yt else 0.0)

    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return round(float(ece), 6)


def compute_brier_score(
    y_true: Sequence[str],
    probs_list: Sequence[Dict[str, float]],
) -> float:
    """Compute multiclass Brier score (lower is better; range [0, 2])."""
    if not y_true or len(y_true) != len(probs_list):
        return float("nan")
    sq_err = 0.0
    for yt, p in zip(y_true, probs_list):
        for c in CLASSES:
            target = 1.0 if yt == c else 0.0
            sq_err += (float(p.get(c, 0.0)) - target) ** 2
    return round(sq_err / len(y_true), 6)


@dataclass
class CalibrationReport:
    temperature: float
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    sample_count: int


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator fitted strictly on held-out human-verified labels."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)
        self.is_fitted = False

    @staticmethod
    def _probs_to_log_probs(probs_list: Sequence[Dict[str, float]]) -> np.ndarray:
        eps = 1e-7
        mat = np.array(
            [[max(eps, float(p.get(c, eps))) for c in CLASSES] for p in probs_list],
            dtype=float,
        )
        return np.log(mat)

    @staticmethod
    def _apply_temp_matrix(log_probs: np.ndarray, temp: float) -> np.ndarray:
        scaled = log_probs / max(temp, 1e-3)
        scaled -= np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(scaled)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def fit(self, y_true: Sequence[str], probs_list: Sequence[Dict[str, float]]) -> CalibrationReport:
        if len(y_true) < 15:
            raise ValueError("Need at least 15 human-verified calibration examples to fit TemperatureScaler.")
        log_probs = self._probs_to_log_probs(probs_list)
        y_idx = np.array([CLASS_TO_IDX[y] for y in y_true], dtype=int)

        def nll(temp: float) -> float:
            p = self._apply_temp_matrix(log_probs, temp)
            chosen = np.clip(p[np.arange(len(y_idx)), y_idx], 1e-9, 1.0)
            return float(-np.mean(np.log(chosen)))

        res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
        self.temperature = round(float(res.x), 4)
        self.is_fitted = True

        cal_probs = [self.calibrate(p) for p in probs_list]
        return CalibrationReport(
            temperature=self.temperature,
            ece_before=compute_ece(y_true, probs_list),
            ece_after=compute_ece(y_true, cal_probs),
            brier_before=compute_brier_score(y_true, probs_list),
            brier_after=compute_brier_score(y_true, cal_probs),
            sample_count=len(y_true),
        )

    def calibrate(self, probs: Dict[str, float]) -> Dict[str, float]:
        if abs(self.temperature - 1.0) < 1e-4:
            return dict(probs)
        lp = self._probs_to_log_probs([probs])
        cal = self._apply_temp_matrix(lp, self.temperature)[0]
        p_pos = round(float(cal[0]), 6)
        p_neg = round(float(cal[1]), 6)
        p_neu = round(max(0.0, 1.0 - p_pos - p_neg), 6)
        return {"POSITIVE": p_pos, "NEGATIVE": p_neg, "NEUTRAL": p_neu}
