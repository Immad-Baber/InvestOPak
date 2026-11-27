"""Step 3: Nested Market-Date Expanding-Window Temporal Validation & Block-Bootstrap CI.

Enforces:
- Expanding market-date outer folds for out-of-sample assessment.
- Inner temporal train/val split strictly inside each outer training fold for tuning,
  ensemble weight selection, calibration, and selective threshold choice.
- Mandatory target-date purging (`max(train.target_end_date) < eval_start_date`)
  plus 5-session embargo buffer on EVERY inner and outer boundary.
- 20-trading-session date-block bootstrap uncertainty intervals to properly handle
  overlapping 20-session return targets and cross-sectional market co-movement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class NestedTemporalFold:
    fold_id: int
    inner_train_df: pd.DataFrame
    inner_val_df: pd.DataFrame
    outer_train_df: pd.DataFrame
    outer_eval_df: pd.DataFrame
    metadata: Dict[str, Any]


def build_nested_expanding_folds(
    df: pd.DataFrame,
    n_outer_folds: int = 4,
    min_outer_train_fraction: float = 0.40,
    inner_val_fraction_of_train: float = 0.22,
    purge_sessions: int = 20,
    embargo_sessions: int = 5,
    date_col: str = "trading_date",
    target_end_col: str = "target_end_date",
) -> List[NestedTemporalFold]:
    """Construct nested expanding-window market-date folds with zero-overlap purging."""
    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col])
    work["_end"] = pd.to_datetime(work[target_end_col])

    unique_dates = sorted(work["_dt"].unique())
    n_dates = len(unique_dates)
    start_outer_idx = int(n_dates * min_outer_train_fraction)
    remaining = n_dates - start_outer_idx
    fold_span = max(1, remaining // n_outer_folds)
    total_gap = purge_sessions + embargo_sessions

    folds: List[NestedTemporalFold] = []

    for f_idx in range(n_outer_folds):
        eval_start_idx = start_outer_idx + f_idx * fold_span
        eval_end_idx = (
            n_dates if f_idx == (n_outer_folds - 1) else min(n_dates, eval_start_idx + fold_span)
        )
        if eval_start_idx <= total_gap + 60 or eval_start_idx >= n_dates:
            continue

        eval_start_dt = unique_dates[eval_start_idx]
        eval_end_dt = unique_dates[eval_end_idx - 1]

        # Outer train strictly purged before outer eval
        outer_tr_last_idx = eval_start_idx - total_gap - 1
        outer_tr_last_dt = unique_dates[outer_tr_last_idx]

        outer_tr_mask = (work["_dt"] <= outer_tr_last_dt) & (work["_end"] < eval_start_dt)
        outer_ev_mask = (work["_dt"] >= eval_start_dt) & (work["_dt"] <= eval_end_dt)

        outer_tr = work[outer_tr_mask].copy()
        outer_ev = work[outer_ev_mask].copy()
        if outer_tr.empty or outer_ev.empty:
            continue

        # Inner temporal split strictly inside outer_tr (for tuning, blend weights, calibration, thresholds)
        tr_dates = sorted(outer_tr["_dt"].unique())
        n_tr_dates = len(tr_dates)
        inner_val_start_idx = int(n_tr_dates * (1.0 - inner_val_fraction_of_train))
        if inner_val_start_idx <= total_gap + 30:
            inner_val_start_idx = max(total_gap + 31, n_tr_dates - 80)

        inner_val_start_dt = tr_dates[inner_val_start_idx]
        inner_tr_last_idx = max(0, inner_val_start_idx - total_gap - 1)
        inner_tr_last_dt = tr_dates[inner_tr_last_idx]

        inner_tr_mask = (outer_tr["_dt"] <= inner_tr_last_dt) & (outer_tr["_end"] < inner_val_start_dt)
        inner_va_mask = outer_tr["_dt"] >= inner_val_start_dt

        inner_tr = outer_tr[inner_tr_mask].copy()
        inner_va = outer_tr[inner_va_mask].copy()
        if inner_tr.empty or inner_va.empty:
            continue

        # Strict non-leakage assertions on EVERY boundary
        assert inner_tr["_dt"].max() < inner_va["_dt"].min(), f"Fold {f_idx+1}: inner train/val date overlap!"
        assert inner_tr["_end"].max() < inner_va["_dt"].min(), f"Fold {f_idx+1}: inner train target overlaps val!"
        assert outer_tr["_dt"].max() < outer_ev["_dt"].min(), f"Fold {f_idx+1}: outer train/eval date overlap!"
        assert outer_tr["_end"].max() < outer_ev["_dt"].min(), f"Fold {f_idx+1}: outer train target overlaps eval!"

        meta = {
            "fold": f_idx + 1,
            "inner_train_samples": int(len(inner_tr)),
            "inner_train_dates": [str(inner_tr["_dt"].min().date()), str(inner_tr["_dt"].max().date())],
            "inner_train_max_target_end": str(inner_tr["_end"].max().date()),
            "inner_val_samples": int(len(inner_va)),
            "inner_val_dates": [str(inner_va["_dt"].min().date()), str(inner_va["_dt"].max().date())],
            "outer_train_samples": int(len(outer_tr)),
            "outer_train_dates": [str(outer_tr["_dt"].min().date()), str(outer_tr["_dt"].max().date())],
            "outer_train_max_target_end": str(outer_tr["_end"].max().date()),
            "outer_eval_samples": int(len(outer_ev)),
            "outer_eval_dates": [str(outer_ev["_dt"].min().date()), str(outer_ev["_dt"].max().date())],
            "purged_outer_boundary_rows": int(((work["_dt"] < eval_start_dt) & (~outer_tr_mask)).sum()),
            "purged_inner_boundary_rows": int(((outer_tr["_dt"] < inner_val_start_dt) & (~inner_tr_mask)).sum()),
            "zero_overlap_verified": True,
        }

        drop_cols = ["_dt", "_end"]
        folds.append(
            NestedTemporalFold(
                fold_id=f_idx + 1,
                inner_train_df=inner_tr.drop(columns=drop_cols).reset_index(drop=True),
                inner_val_df=inner_va.drop(columns=drop_cols).reset_index(drop=True),
                outer_train_df=outer_tr.drop(columns=drop_cols).reset_index(drop=True),
                outer_eval_df=outer_ev.drop(columns=drop_cols).reset_index(drop=True),
                metadata=meta,
            )
        )

    return folds


def date_block_bootstrap_ci(
    dates: pd.Series,
    metric_fn: Callable[[np.ndarray], float],
    block_trading_days: int = 20,
    n_bootstrap: int = 400,
    alpha: float = 0.05,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute non-overlapping date-block bootstrap 95% confidence interval.

    Groups observations into contiguous 20-trading-session calendar blocks so
    resampling respects overlapping 20-session return autocorrelation and
    cross-sectional correlation across stocks on the same day.
    """
    dt_vals = pd.to_datetime(dates).reset_index(drop=True)
    uniq = sorted(dt_vals.unique())
    if len(uniq) == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n_blocks": 0}

    date_to_block = {d: i // block_trading_days for i, d in enumerate(uniq)}
    block_ids = dt_vals.map(date_to_block).to_numpy()
    unique_blocks = np.unique(block_ids)
    block_to_indices = [np.where(block_ids == b)[0] for b in unique_blocks]
    n_blocks = len(block_to_indices)

    all_idx = np.arange(len(dt_vals))
    point = float(metric_fn(all_idx))
    if n_blocks < 3:
        return {"point": round(point, 4), "ci_low": None, "ci_high": None, "n_blocks": int(n_blocks)}

    rng = np.random.default_rng(random_state)
    boot_vals = []
    for _ in range(n_bootstrap):
        sampled_b = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_to_indices[b] for b in sampled_b])
        val = metric_fn(idx)
        if np.isfinite(val):
            boot_vals.append(float(val))

    if not boot_vals:
        return {"point": round(point, 4), "ci_low": None, "ci_high": None, "n_blocks": int(n_blocks)}

    lo = float(np.quantile(boot_vals, alpha / 2.0))
    hi = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    return {
        "point": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_blocks": int(n_blocks),
        "block_trading_days": int(block_trading_days),
    }
