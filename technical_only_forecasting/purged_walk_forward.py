"""Phase 5: Marcos Lopez de Prado Purged & Embargoed Walk-Forward Time-Series Splitter."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config as cfg

logger = logging.getLogger("technical_forecasting.validation")


@dataclass
class WalkForwardFold:
    fold_year: int
    inner_train_df: pd.DataFrame
    inner_val_df: pd.DataFrame
    outer_train_df: pd.DataFrame
    outer_eval_df: pd.DataFrame
    metadata: Dict[str, Any]


class StrictTrainPreprocessor:
    """Preprocessor fitted strictly on training data (zero test leakage)."""

    def __init__(self, feature_cols: List[str]):
        self.feature_cols = feature_cols
        self.medians: Dict[str, float] = {}
        self.scaler = StandardScaler()
        self.active_cols: List[str] = []

    def fit(self, df: pd.DataFrame) -> StrictTrainPreprocessor:
        self.active_cols = [c for c in self.feature_cols if c in df.columns]
        X = df[self.active_cols].copy()
        for col in self.active_cols:
            med = float(X[col].median())
            self.medians[col] = 0.0 if np.isnan(med) else med
            X[col] = X[col].fillna(self.medians[col])
        # Replace remaining infinities
        X = np.nan_to_num(X.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        self.scaler.fit(X)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.active_cols].copy()
        for col in self.active_cols:
            fill_val = self.medians.get(col, 0.0)
            X[col] = X[col].fillna(fill_val)
        X_arr = np.nan_to_num(X.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
        return self.scaler.transform(X_arr)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def build_purged_walk_forward_folds(
    df: pd.DataFrame,
    eval_years: List[int],
    horizon_sessions: int = 20,
    embargo_sessions: int = 5,
    inner_val_fraction: float = 0.18,
    date_col: str = "trading_date",
    target_end_col: str = "target_end_date_20d",
) -> List[WalkForwardFold]:
    """Generate purged, embargoed expanding walk-forward folds."""
    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col])
    work["_end"] = pd.to_datetime(work[target_end_col])
    work["_yr"] = work["_dt"].dt.year

    all_dates = sorted(work["_dt"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    total_purge_gap = horizon_sessions + embargo_sessions

    folds: List[WalkForwardFold] = []

    for yr in eval_years:
        eval_mask = work["_yr"] == yr
        outer_eval = work[eval_mask].copy()
        if len(outer_eval) == 0:
            continue

        eval_start_dt = outer_eval["_dt"].min()
        eval_start_idx = date_to_idx[eval_start_dt]

        # Purge threshold: the latest allowed training trading date is eval_start_idx - total_purge_gap
        cutoff_idx = max(0, eval_start_idx - total_purge_gap)
        cutoff_dt = all_dates[cutoff_idx]

        # Outer train: trading date <= cutoff_dt AND target realized before eval_start_dt
        outer_train_mask = (work["_dt"] <= cutoff_dt) & (work["_end"] < eval_start_dt)
        outer_train = work[outer_train_mask].copy()

        if len(outer_train) < 500:
            continue

        # Split inner train and inner validation chronologically
        train_dates = sorted(outer_train["_dt"].unique())
        n_dates = len(train_dates)
        split_point = int(n_dates * (1.0 - inner_val_fraction))
        inner_val_start_dt = train_dates[split_point]
        inner_val_start_idx = date_to_idx[inner_val_start_dt]

        inner_cutoff_idx = max(0, inner_val_start_idx - total_purge_gap)
        inner_cutoff_dt = all_dates[inner_cutoff_idx]

        inner_train_mask = (outer_train["_dt"] <= inner_cutoff_dt) & (outer_train["_end"] < inner_val_start_dt)
        inner_train = outer_train[inner_train_mask].copy()
        inner_val = outer_train[outer_train["_dt"] >= inner_val_start_dt].copy()

        meta = {
            "eval_year": yr,
            "outer_train_samples": len(outer_train),
            "outer_eval_samples": len(outer_eval),
            "inner_train_samples": len(inner_train),
            "inner_val_samples": len(inner_val),
            "outer_train_start": str(outer_train["_dt"].min().date()),
            "outer_train_end": str(outer_train["_dt"].max().date()),
            "eval_start": str(outer_eval["_dt"].min().date()),
            "eval_end": str(outer_eval["_dt"].max().date()),
            "purging_sessions": horizon_sessions,
            "embargo_sessions": embargo_sessions,
        }

        folds.append(
            WalkForwardFold(
                fold_year=yr,
                inner_train_df=inner_train,
                inner_val_df=inner_val,
                outer_train_df=outer_train,
                outer_eval_df=outer_eval,
                metadata=meta,
            )
        )

    logger.info("Built %d expanding purged walk-forward folds.", len(folds))
    return folds
