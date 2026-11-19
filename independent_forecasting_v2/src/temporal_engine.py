"""Shared Temporal Validation, Purging, Block-Bootstrap CI & Part 13 Prediction Contract Engine.

Enforces all Part 11 & Part 13 guarantees:
- Label-end-aware purging: max(training_label_end_date) < evaluation_start_date + embargo.
- Horizon-specific purging (never reuses 20-day purge for 1d, 5d, 60d, or 120d horizons).
- Expanding-window AND rolling-window (3y / 5y / 10y) annual chronological splits.
- Inner chronological train/val split strictly inside each outer training window.
- Date-block bootstrap 95% confidence intervals accounting for overlapping horizons & cross-sectional dependence.
- Standardized Part 13 independent model prediction contract + append-only forward paper-test ledger.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


REQUIRED_CONTRACT_COLUMNS: List[str] = [
    "ticker",
    "as_of_timestamp",
    "prediction_generated_at",
    "target_horizon_sessions",
    "target_definition",
    "model_family",
    "model_version",
    "training_cutoff",
    "feature_version",
    "data_version",
    "p_bearish",
    "p_sideways",
    "p_bullish",
    "predicted_return",
    "prediction_status",
    "data_quality_flags",
    "feature_availability_flags",
    "source_provenance",
]


@dataclass
class TemporalSplitFold:
    fold_label: str
    eval_year: int
    window_mode: str
    inner_train_df: pd.DataFrame
    inner_val_df: pd.DataFrame
    outer_train_df: pd.DataFrame
    outer_eval_df: pd.DataFrame
    metadata: Dict[str, Any]


def build_annual_walk_forward_folds(
    df: pd.DataFrame,
    eval_years: List[int],
    horizon_sessions: int = 20,
    embargo_sessions: int = 5,
    window_mode: str = "expanding",
    rolling_years: Optional[int] = None,
    inner_val_fraction: float = 0.18,
    min_train_rows: int = 500,
    min_eval_rows: int = 100,
    date_col: str = "trading_date",
    target_end_col: str = "target_end_date",
) -> List[TemporalSplitFold]:
    """Build strictly purged annual chronological folds (expanding or rolling N-year).

    Guarantees on EVERY fold (both inner and outer):
        max(train[date_col]) < min(eval[date_col])
        max(train[target_end_col]) < min(eval[date_col])
    """
    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col])
    work["_end"] = pd.to_datetime(work[target_end_col])
    work["_yr"] = work["_dt"].dt.year

    all_dates = sorted(work["_dt"].unique())
    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    total_gap = int(horizon_sessions) + int(embargo_sessions)

    folds: List[TemporalSplitFold] = []

    for yr in eval_years:
        ev_mask = work["_yr"] == yr
        outer_ev = work[ev_mask].copy()
        if len(outer_ev) < min_eval_rows:
            continue

        eval_start_dt = outer_ev["_dt"].min()
        eval_start_pos = date_to_pos[eval_start_dt]
        if eval_start_pos <= total_gap + 20:
            continue

        tr_last_pos = eval_start_pos - total_gap - 1
        tr_last_dt = all_dates[tr_last_pos]

        tr_mask = (work["_dt"] <= tr_last_dt) & (work["_end"] < eval_start_dt)
        if window_mode == "rolling" and rolling_years is not None:
            roll_start_dt = eval_start_dt - pd.DateOffset(years=int(rolling_years))
            tr_mask = tr_mask & (work["_dt"] >= roll_start_dt)

        outer_tr = work[tr_mask].copy()
        if len(outer_tr) < min_train_rows:
            continue

        # Inner temporal split strictly inside outer_tr
        tr_dates = sorted(outer_tr["_dt"].unique())
        n_tr_d = len(tr_dates)
        if n_tr_d < total_gap + 40:
            continue
        inner_val_start_idx = max(total_gap + 20, int(n_tr_d * (1.0 - inner_val_fraction)))
        if inner_val_start_idx >= n_tr_d - 5:
            continue

        inner_val_start_dt = tr_dates[inner_val_start_idx]
        inner_tr_last_dt = tr_dates[max(0, inner_val_start_idx - total_gap - 1)]

        inner_tr = outer_tr[(outer_tr["_dt"] <= inner_tr_last_dt) & (outer_tr["_end"] < inner_val_start_dt)].copy()
        inner_va = outer_tr[outer_tr["_dt"] >= inner_val_start_dt].copy()
        if len(inner_tr) < max(200, min_train_rows // 3) or len(inner_va) < 50:
            continue

        # Strict assertions
        assert inner_tr["_end"].max() < inner_va["_dt"].min(), f"Inner purge violation in {yr}!"
        assert outer_tr["_end"].max() < outer_ev["_dt"].min(), f"Outer purge violation in {yr}!"

        meta = {
            "fold_label": f"{window_mode}_{yr}",
            "eval_year": int(yr),
            "window_mode": window_mode,
            "rolling_years": rolling_years,
            "horizon_sessions": int(horizon_sessions),
            "embargo_sessions": int(embargo_sessions),
            "inner_train_samples": int(len(inner_tr)),
            "inner_val_samples": int(len(inner_va)),
            "outer_train_samples": int(len(outer_tr)),
            "outer_eval_samples": int(len(outer_ev)),
            "outer_train_dates": [str(outer_tr["_dt"].min().date()), str(outer_tr["_dt"].max().date())],
            "outer_train_max_target_end": str(outer_tr["_end"].max().date()),
            "outer_eval_dates": [str(outer_ev["_dt"].min().date()), str(outer_ev["_dt"].max().date())],
            "zero_overlap_verified": True,
        }
        drop_c = ["_dt", "_end", "_yr"]
        folds.append(
            TemporalSplitFold(
                fold_label=meta["fold_label"],
                eval_year=int(yr),
                window_mode=window_mode,
                inner_train_df=inner_tr.drop(columns=drop_c).reset_index(drop=True),
                inner_val_df=inner_va.drop(columns=drop_c).reset_index(drop=True),
                outer_train_df=outer_tr.drop(columns=drop_c).reset_index(drop=True),
                outer_eval_df=outer_ev.drop(columns=drop_c).reset_index(drop=True),
                metadata=meta,
            )
        )
    return folds


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Compute standardized multiclass classification metrics (3-class: 0=BEAR, 1=SIDE, 2=BULL)."""
    y_true = np.asarray(y_true, dtype=int)
    p = np.asarray(y_proba, dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y_pred = np.argmax(p, axis=1)

    n = len(y_true)
    y_oh = np.zeros((n, 3), dtype=float)
    y_oh[np.arange(n), y_true] = 1.0
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))

    p_f1 = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    p_pr = precision_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    p_rc = recall_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    sup = np.bincount(y_true, minlength=3)

    return {
        "samples": int(n),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, p, labels=[0, 1, 2])), 4),
        "multiclass_brier": round(brier, 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "per_class": {
            "BEARISH": {"f1": round(float(p_f1[0]), 4), "precision": round(float(p_pr[0]), 4), "recall": round(float(p_rc[0]), 4), "support": int(sup[0])},
            "SIDEWAYS": {"f1": round(float(p_f1[1]), 4), "precision": round(float(p_pr[1]), 4), "recall": round(float(p_rc[1]), 4), "support": int(sup[1])},
            "BULLISH": {"f1": round(float(p_f1[2]), 4), "precision": round(float(p_pr[2]), 4), "recall": round(float(p_rc[2]), 4), "support": int(sup[2])},
        },
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 1e-12 else 0.0
    dir_acc = float(np.mean(np.sign(y_true) == np.sign(y_pred)) * 100.0)
    return {
        "samples": int(len(y_true)),
        "mae_pct": round(mae, 4),
        "rmse_pct": round(rmse, 4),
        "r2": round(r2, 4),
        "directional_agreement_pct": round(dir_acc, 2),
        "bias_pct": round(float(np.mean(y_pred - y_true)), 4),
    }


def date_block_bootstrap_ci(
    dates: pd.Series,
    metric_fn: Callable[[np.ndarray], float],
    block_sessions: int = 20,
    n_boot: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Non-overlapping date-block bootstrap 95% CI respecting horizon overlap & cross-sectional co-movement."""
    dt = pd.to_datetime(dates).reset_index(drop=True)
    uniq = sorted(dt.unique())
    if not uniq:
        return {"point": None, "ci_low": None, "ci_high": None, "n_blocks": 0}
    d2b = {d: i // max(int(block_sessions), 1) for i, d in enumerate(uniq)}
    bids = dt.map(d2b).to_numpy()
    ub = np.unique(bids)
    b2idx = [np.where(bids == b)[0] for b in ub]
    nb = len(b2idx)
    pt = float(metric_fn(np.arange(len(dt))))
    if nb < 3:
        return {"point": round(pt, 4), "ci_low": None, "ci_high": None, "n_blocks": int(nb)}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sb = rng.integers(0, nb, size=nb)
        idx = np.concatenate([b2idx[b] for b in sb])
        v = metric_fn(idx)
        if np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return {"point": round(pt, 4), "ci_low": None, "ci_high": None, "n_blocks": int(nb)}
    return {
        "point": round(pt, 4),
        "ci_low": round(float(np.quantile(vals, 0.025)), 4),
        "ci_high": round(float(np.quantile(vals, 0.975)), 4),
        "n_blocks": int(nb),
        "block_sessions": int(block_sessions),
    }


def build_standardized_oof_contract(
    eval_df: pd.DataFrame,
    probs: np.ndarray,
    predicted_return: Optional[np.ndarray],
    target_horizon_sessions: int,
    target_definition: str,
    model_family: str,
    model_version: str,
    training_cutoffs: List[str],
    feature_version: str,
    data_version: str,
    source_provenance: str,
    data_quality_flags: Optional[List[str]] = None,
    feature_availability_flags: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Build validated Part 13 standardized out-of-fold prediction table."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 0.0, 1.0)
    row_sums = p.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    p = p / row_sums

    assert np.all(np.isfinite(p)), "Non-finite probabilities detected!"
    assert np.all((p >= 0.0) & (p <= 1.0)), "Probabilities out of [0,1]!"
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5), "Probabilities do not sum to 1!"

    now_iso = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()
    ticker_col = "effective_ticker" if "effective_ticker" in eval_df.columns else "canonical_ticker"
    ts_col = "prediction_timestamp" if "prediction_timestamp" in eval_df.columns else "trading_date"

    n = len(eval_df)
    out = pd.DataFrame(
        {
            "ticker": eval_df[ticker_col].astype(str).to_numpy(),
            "as_of_timestamp": eval_df[ts_col].astype(str).to_numpy(),
            "prediction_generated_at": now_iso,
            "target_horizon_sessions": int(target_horizon_sessions),
            "target_definition": str(target_definition),
            "model_family": str(model_family),
            "model_version": str(model_version),
            "training_cutoff": training_cutoffs,
            "feature_version": str(feature_version),
            "data_version": str(data_version),
            "p_bearish": np.round(p[:, 0], 6),
            "p_sideways": np.round(p[:, 1], 6),
            "p_bullish": np.round(p[:, 2], 6),
            "predicted_return": np.round(np.asarray(predicted_return, dtype=float), 4) if predicted_return is not None else np.nan,
            "prediction_status": "OOF_AVAILABLE",
            "data_quality_flags": data_quality_flags if data_quality_flags is not None else ["RAW_PRICE_RETURN"] * n,
            "feature_availability_flags": feature_availability_flags if feature_availability_flags is not None else ["COMPLETE"] * n,
            "source_provenance": str(source_provenance),
        }
    )
    assert list(out.columns) == REQUIRED_CONTRACT_COLUMNS
    return out


def initialize_forward_paper_ledger(ledger_dir: Path) -> Path:
    """Initialize append-only forward paper-testing ledger for genuinely unseen future PSX sessions."""
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_dir / "forward_paper_predictions_ledger.csv"
    if not ledger_path.exists():
        cols = REQUIRED_CONTRACT_COLUMNS + ["actual_outcome_date", "actual_return_pct", "actual_direction", "evaluated_at"]
        pd.DataFrame(columns=cols).to_csv(ledger_path, index=False)
    return ledger_path
