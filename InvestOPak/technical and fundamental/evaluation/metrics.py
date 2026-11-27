"""Statistical, Calibration & Subgroup Evaluation Metrics for Module 1.

Computes:
- Multiclass Classification: Accuracy, Balanced Accuracy, Macro F1, Weighted F1,
  Macro/Weighted Precision & Recall, Per-class F1/Precision/Recall, Confusion Matrix,
  ROC-AUC (OvR), Multiclass Log Loss, Multiclass Brier Score, Expected Calibration
  Error (ECE), Calibration Curves, and Class Imbalance reporting.
- Regression: MAE, RMSE, Median Absolute Error, R2, Directional Agreement,
  Prediction Bias, Pearson Correlation, and Error Distribution quantiles.
- Validation-only Probability Calibration (Temperature Scaling) & Empirical
  Confidence Category Calibration.
- Subgroup breakdowns by Stock, Sector, Year, and Forecast-Return Magnitude.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.metrics")


def compute_multiclass_brier_score(y_true: np.ndarray, y_proba: np.ndarray, n_classes: int = 3) -> float:
    """Compute multiclass Brier score: mean(sum_k (p_ik - y_ik)^2)."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_onehot = np.zeros((len(y_true), n_classes), dtype=float)
    y_onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))


def compute_calibration_summary(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute top-label Expected Calibration Error (ECE) and per-class calibration curves."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    n = len(y_true)
    if n == 0:
        return {"ece": None, "top_label_bins": [], "per_class_curves": {}}

    conf = np.max(y_proba, axis=1)
    preds = np.argmax(y_proba, axis=1)
    correct = (preds == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    top_bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(conf[mask].mean())
            emp_acc = float(correct[mask].mean())
            ece += (cnt / n) * abs(emp_acc - avg_conf)
            top_bins.append(
                {
                    "bin": f"[{lo:.1f}, {hi:.1f}]",
                    "count": cnt,
                    "mean_predicted_prob": round(avg_conf, 4),
                    "empirical_accuracy": round(emp_acc, 4),
                    "gap": round(emp_acc - avg_conf, 4),
                }
            )

    class_names = {0: "BEARISH", 1: "SIDEWAYS", 2: "BULLISH"}
    per_class_curves: Dict[str, List[Dict[str, Any]]] = {}
    for cls_idx, cls_name in class_names.items():
        probs_c = y_proba[:, cls_idx]
        actual_c = (y_true == cls_idx).astype(float)
        curve_bins = []
        for i in range(5):
            lo, hi = i * 0.2, (i + 1) * 0.2
            mask = (probs_c >= lo) & (probs_c <= hi if i == 4 else probs_c < hi)
            cnt = int(mask.sum())
            if cnt > 0:
                curve_bins.append(
                    {
                        "bin": f"[{lo:.1f}, {hi:.1f}]",
                        "count": cnt,
                        "mean_predicted_prob": round(float(probs_c[mask].mean()), 4),
                        "empirical_freq": round(float(actual_c[mask].mean()), 4),
                    }
                )
        per_class_curves[cls_name] = curve_bins

    return {
        "ece": round(float(ece), 4),
        "top_label_bins": top_bins,
        "per_class_curves": per_class_curves,
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive multi-class classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    weighted_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    per_class_rec = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    actual_counts = np.bincount(y_true, minlength=3)
    pred_counts = np.bincount(y_pred, minlength=3)
    total = max(len(y_true), 1)

    res: Dict[str, Any] = {
        "sample_count": int(len(y_true)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "confusion_matrix": cm,
        "confusion_matrix_labels": ["BEARISH", "SIDEWAYS", "BULLISH"],
        "class_distribution": {
            "actual": {
                "BEARISH": int(actual_counts[0]),
                "SIDEWAYS": int(actual_counts[1]),
                "BULLISH": int(actual_counts[2]),
            },
            "actual_pct": {
                "BEARISH": round(float(actual_counts[0] / total * 100.0), 2),
                "SIDEWAYS": round(float(actual_counts[1] / total * 100.0), 2),
                "BULLISH": round(float(actual_counts[2] / total * 100.0), 2),
            },
            "predicted": {
                "BEARISH": int(pred_counts[0]),
                "SIDEWAYS": int(pred_counts[1]),
                "BULLISH": int(pred_counts[2]),
            },
        },
        "per_class": {
            "BEARISH": {
                "f1": round(float(per_class_f1[0]), 4),
                "precision": round(float(per_class_prec[0]), 4),
                "recall": round(float(per_class_rec[0]), 4),
                "support": int(actual_counts[0]),
            },
            "SIDEWAYS": {
                "f1": round(float(per_class_f1[1]), 4),
                "precision": round(float(per_class_prec[1]), 4),
                "recall": round(float(per_class_rec[1]), 4),
                "support": int(actual_counts[1]),
            },
            "BULLISH": {
                "f1": round(float(per_class_f1[2]), 4),
                "precision": round(float(per_class_prec[2]), 4),
                "recall": round(float(per_class_rec[2]), 4),
                "support": int(actual_counts[2]),
            },
        },
    }

    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=float)
        probs = np.clip(probs, 1e-12, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        try:
            if len(np.unique(y_true)) == 3:
                res["roc_auc_ovr"] = round(float(roc_auc_score(y_true, probs, multi_class="ovr")), 4)
            else:
                res["roc_auc_ovr"] = None
        except Exception:
            res["roc_auc_ovr"] = None

        try:
            res["log_loss"] = round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 4)
        except Exception:
            res["log_loss"] = None

        try:
            res["multiclass_brier_score"] = round(compute_multiclass_brier_score(y_true, probs), 4)
        except Exception:
            res["multiclass_brier_score"] = None

        cal = compute_calibration_summary(y_true, probs)
        res["expected_calibration_error"] = cal["ece"]
        res["calibration_summary"] = cal

    return res


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Any]:
    """Calculate quantitative return prediction regression metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    med_ae = float(median_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 1e-12 else 0.0

    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    bias = float(np.mean(errors))

    # Directional agreement (sign match, excluding exact zeros from denominator if any)
    sign_match = np.sign(y_true) == np.sign(y_pred)
    directional_accuracy = float(np.mean(sign_match) * 100.0)

    try:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])
        if np.isnan(corr):
            corr = 0.0
    except Exception:
        corr = 0.0

    return {
        "sample_count": int(len(y_true)),
        "mae": round(mae, 4),
        "median_ae": round(med_ae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "r2_score": round(r2, 4),
        "directional_hit_rate_pct": round(directional_accuracy, 2),
        "directional_accuracy_pct": round(directional_accuracy, 2),
        "prediction_bias_pct": round(bias, 4),
        "pearson_correlation": round(corr, 4),
        "mean_actual_return_pct": round(float(np.mean(y_true)), 4),
        "mean_predicted_return_pct": round(float(np.mean(y_pred)), 4),
        "error_distribution": {
            "std": round(float(np.std(errors)), 4),
            "p05": round(float(np.quantile(errors, 0.05)), 4),
            "p25": round(float(np.quantile(errors, 0.25)), 4),
            "p50": round(float(np.quantile(errors, 0.50)), 4),
            "p75": round(float(np.quantile(errors, 0.75)), 4),
            "p95": round(float(np.quantile(errors, 0.95)), 4),
            "abs_err_p90": round(float(np.quantile(abs_errors, 0.90)), 4),
            "abs_err_p95": round(float(np.quantile(abs_errors, 0.95)), 4),
        },
    }


class TemperatureScalingCalibrator:
    """Post-hoc multiclass temperature scaling fitted strictly on chronological validation data.

    Preserves class ordering (argmax) while shrinking overconfident logits if doing so
    improves validation multiclass log-loss. Never fitted on the final test set.
    """

    def __init__(self, temperature: float = 1.0, applied: bool = False) -> None:
        self.temperature = float(temperature)
        self.applied = bool(applied)
        self.val_log_loss_before: Optional[float] = None
        self.val_log_loss_after: Optional[float] = None
        self.val_ece_before: Optional[float] = None
        self.val_ece_after: Optional[float] = None

    @staticmethod
    def _apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
        logits = np.log(p) / max(float(T), 1e-4)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / exp_l.sum(axis=1, keepdims=True)

    def fit(self, val_probs: np.ndarray, y_val: np.ndarray) -> "TemperatureScalingCalibrator":
        y_val = np.asarray(y_val, dtype=int)
        p_raw = np.clip(np.asarray(val_probs, dtype=float), 1e-12, 1.0)
        p_raw = p_raw / p_raw.sum(axis=1, keepdims=True)

        ll_before = float(log_loss(y_val, p_raw, labels=[0, 1, 2]))
        ece_before = float(compute_calibration_summary(y_val, p_raw)["ece"] or 0.0)
        self.val_log_loss_before = round(ll_before, 4)
        self.val_ece_before = round(ece_before, 4)

        def objective(T: float) -> float:
            cal_p = self._apply_temperature(p_raw, T)
            return float(log_loss(y_val, cal_p, labels=[0, 1, 2]))

        opt = minimize_scalar(objective, bounds=(0.5, 5.0), method="bounded")
        best_T = float(opt.x)
        cal_best = self._apply_temperature(p_raw, best_T)
        ll_after = float(log_loss(y_val, cal_best, labels=[0, 1, 2]))
        ece_after = float(compute_calibration_summary(y_val, cal_best)["ece"] or 0.0)

        # Apply only if validation log-loss actually improves meaningfully
        if ll_after < ll_before - 1e-4:
            self.temperature = round(best_T, 4)
            self.applied = True
            self.val_log_loss_after = round(ll_after, 4)
            self.val_ece_after = round(ece_after, 4)
        else:
            self.temperature = 1.0
            self.applied = False
            self.val_log_loss_after = round(ll_before, 4)
            self.val_ece_after = round(ece_before, 4)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.applied or abs(self.temperature - 1.0) < 1e-6:
            p = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
            return p / p.sum(axis=1, keepdims=True)
        return self._apply_temperature(probs, self.temperature)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": "temperature_scaling_validation_only",
            "temperature": self.temperature,
            "applied": self.applied,
            "val_log_loss_before": self.val_log_loss_before,
            "val_log_loss_after": self.val_log_loss_after,
            "val_ece_before": self.val_ece_before,
            "val_ece_after": self.val_ece_after,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TemperatureScalingCalibrator":
        if not data:
            return cls(temperature=1.0, applied=False)
        obj = cls(
            temperature=float(data.get("temperature", 1.0)),
            applied=bool(data.get("applied", False)),
        )
        obj.val_log_loss_before = data.get("val_log_loss_before")
        obj.val_log_loss_after = data.get("val_log_loss_after")
        obj.val_ece_before = data.get("val_ece_before")
        obj.val_ece_after = data.get("val_ece_after")
        return obj


def build_validation_confidence_table(
    val_probs: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, Any]:
    """Derive evidence-based confidence categories strictly from validation reliability."""
    y_val = np.asarray(y_val, dtype=int)
    p = np.asarray(val_probs, dtype=float)
    max_p = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y_val).astype(float)

    buckets = [
        ("LOW", 0.0, 0.42),
        ("MODERATE", 0.42, 0.55),
        ("ELEVATED", 0.55, 1.01),
    ]
    rows = []
    for name, lo, hi in buckets:
        mask = (max_p >= lo) & (max_p < hi)
        cnt = int(mask.sum())
        emp_acc = round(float(correct[mask].mean()), 4) if cnt > 0 else None
        rows.append(
            {
                "band": name,
                "prob_range": [lo, min(hi, 1.0)],
                "val_samples": cnt,
                "val_empirical_accuracy": emp_acc,
            }
        )
    overall_val_acc = round(float(correct.mean()), 4) if len(correct) > 0 else 0.0
    return {
        "overall_val_accuracy": overall_val_acc,
        "bands": rows,
        "note": (
            "Confidence labels are grounded in validation empirical accuracy; "
            "a high maximum probability is never automatically labeled HIGH CONFIDENCE "
            "unless validation accuracy supports it (>= 0.60 with >= 50 validation samples)."
        ),
    }


def assign_calibrated_confidence_category(
    max_prob: float,
    confidence_table: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Assign an honest confidence category grounded in validation reliability."""
    if not confidence_table or not confidence_table.get("bands"):
        return (
            "UNCALIBRATED_LOW",
            "No validation calibration table available; treat probability as low-confidence signal.",
        )

    matched_band = None
    for b in confidence_table["bands"]:
        lo, hi = b["prob_range"]
        if lo <= max_prob <= hi:
            matched_band = b
            break
    if matched_band is None:
        matched_band = confidence_table["bands"][-1]

    emp_acc = matched_band.get("val_empirical_accuracy")
    cnt = int(matched_band.get("val_samples", 0))
    if emp_acc is None or cnt < 30:
        return (
            "LOW_EVIDENCE",
            f"Limited validation evidence (n={cnt}) in probability band {matched_band['prob_range']}.",
        )
    if emp_acc >= 0.60 and cnt >= 50:
        return (
            "ELEVATED_EVIDENCE",
            f"Validation empirical accuracy in this probability band is {emp_acc*100:.1f}% (n={cnt}).",
        )
    if emp_acc >= 0.45:
        return (
            "MODERATE_UNCERTAINTY",
            f"Validation empirical accuracy in this probability band is {emp_acc*100:.1f}% (n={cnt}); meaningful forecast uncertainty remains.",
        )
    return (
        "HIGH_UNCERTAINTY",
        f"Validation empirical accuracy in this probability band is only {emp_acc*100:.1f}% (n={cnt}); weak predictive certainty.",
    )


def evaluate_subgroups(
    df_eval: pd.DataFrame,
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
    y_proba: np.ndarray,
    y_true_reg: np.ndarray,
    y_pred_reg: np.ndarray,
    date_col: str = "trading_date",
) -> Dict[str, Any]:
    """Produce breakdown metrics by Year, Sector, Stock (summary + top/bottom), and Forecast Magnitude."""
    work = df_eval.reset_index(drop=True).copy()
    work["_y_cls"] = np.asarray(y_true_cls, dtype=int)
    work["_p_cls"] = np.asarray(y_pred_cls, dtype=int)
    work["_y_reg"] = np.asarray(y_true_reg, dtype=float)
    work["_p_reg"] = np.asarray(y_pred_reg, dtype=float)
    work["_year"] = pd.to_datetime(work[date_col]).dt.year.astype(str)

    def _summarize_group(g: pd.DataFrame) -> Dict[str, Any]:
        yt_c = g["_y_cls"].values
        yp_c = g["_p_cls"].values
        yt_r = g["_y_reg"].values
        yp_r = g["_p_reg"].values
        return {
            "samples": int(len(g)),
            "accuracy": round(float(accuracy_score(yt_c, yp_c)), 4),
            "macro_f1": round(float(f1_score(yt_c, yp_c, average="macro", zero_division=0)), 4),
            "mae_pct": round(float(mean_absolute_error(yt_r, yp_r)), 4),
            "rmse_pct": round(float(np.sqrt(mean_squared_error(yt_r, yp_r))), 4),
            "r2": round(float(r2_score(yt_r, yp_r)), 4) if len(g) > 1 and np.var(yt_r) > 1e-12 else None,
            "directional_agreement_pct": round(float(np.mean(np.sign(yt_r) == np.sign(yp_r)) * 100.0), 2),
            "bias_pct": round(float(np.mean(yp_r - yt_r)), 4),
        }

    by_year = {yr: _summarize_group(g) for yr, g in work.groupby("_year") if len(g) >= 5}

    by_sector: Dict[str, Any] = {}
    if "sector_canonical" in work.columns:
        for sec, g in work.groupby("sector_canonical"):
            if len(g) >= 20:
                by_sector[str(sec)] = _summarize_group(g)

    by_stock: Dict[str, Any] = {}
    t_col = "effective_ticker" if "effective_ticker" in work.columns else "canonical_ticker"
    if t_col in work.columns:
        for tkr, g in work.groupby(t_col):
            if len(g) >= 15:
                by_stock[str(tkr)] = _summarize_group(g)

    # Forecast-return magnitude buckets (quartiles of predicted return)
    by_magnitude: Dict[str, Any] = {}
    try:
        bins = pd.qcut(work["_p_reg"], q=4, duplicates="drop")
        for b_label, g in work.groupby(bins, observed=True):
            by_magnitude[str(b_label)] = {
                **_summarize_group(g),
                "mean_actual_return_pct": round(float(g["_y_reg"].mean()), 4),
                "mean_predicted_return_pct": round(float(g["_p_reg"].mean()), 4),
            }
    except Exception:
        pass

    stock_maes = [v["mae_pct"] for v in by_stock.values()]
    stock_f1s = [v["macro_f1"] for v in by_stock.values()]
    return {
        "by_year": by_year,
        "by_sector": by_sector,
        "by_forecast_magnitude_quartile": by_magnitude,
        "by_stock_summary": {
            "stocks_evaluated": len(by_stock),
            "median_stock_mae_pct": round(float(np.median(stock_maes)), 4) if stock_maes else None,
            "median_stock_macro_f1": round(float(np.median(stock_f1s)), 4) if stock_f1s else None,
            "best_5_stocks_by_mae": dict(sorted(by_stock.items(), key=lambda kv: kv[1]["mae_pct"])[:5]),
            "worst_5_stocks_by_mae": dict(sorted(by_stock.items(), key=lambda kv: kv[1]["mae_pct"], reverse=True)[:5]),
        },
        "by_stock_all": by_stock,
    }
