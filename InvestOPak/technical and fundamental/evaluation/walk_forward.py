"""Chronological Walk-Forward Train/Validation/Test Splitter for Module 1.

Enforces zero-lookahead, strict chronological splitting, and mandatory purging
of 20-trading-day overlapping target windows.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.walkforward")


class WalkForwardSplitter:
    """Performs chronological splitting with label purging to prevent overlap leakage."""

    def __init__(
        self,
        train_ratio: float = settings.TRAIN_RATIO,
        val_ratio: float = settings.VAL_RATIO,
        test_ratio: float = settings.TEST_RATIO,
        purge_window_days: int = settings.PURGE_WINDOW_DAYS,
        prediction_horizon_days: Optional[int] = None,
        embargo_days: int = 0
    ):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.purge_window = prediction_horizon_days if prediction_horizon_days is not None else purge_window_days
        self.embargo_days = embargo_days

    def split(
        self,
        df: pd.DataFrame,
        date_col: str = "date"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Split DataFrame into Train, Validation, and untouched Test sets.
        
        Applies a purge buffer of `purge_window` trading days between sets to
        ensure that the 20-day forward return labels of the training observations
        do not overlap with the features of the validation observations.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        # Ensure strict chronological order
        clean = df.copy()
        if date_col in clean.columns:
            clean["_dt"] = pd.to_datetime(clean[date_col])
        elif isinstance(clean.index, pd.DatetimeIndex):
            clean["_dt"] = clean.index
            clean[date_col] = clean.index
        else:
            clean["_dt"] = pd.to_datetime(clean.index)
            clean[date_col] = clean["_dt"]
        clean = clean.sort_values("_dt")

        unique_dates = sorted(clean["_dt"].unique())
        n_dates = len(unique_dates)

        if n_dates < 60:
            raise ValueError(f"Insufficient unique trading sessions ({n_dates} < 60) for walk-forward evaluation.")

        train_idx = int(n_dates * self.train_ratio)
        val_idx = int(n_dates * (self.train_ratio + self.val_ratio))

        train_cutoff_date = unique_dates[train_idx]
        val_cutoff_date = unique_dates[val_idx]

        # 1. Raw Train Set
        train_mask = clean["_dt"] < train_cutoff_date
        train_df = clean[train_mask].copy()

        # Apply PURGE to the end of train set:
        # Drop the last `purge_window` unique dates from train so their 20d future target
        # doesn't extend into the validation evaluation period.
        train_dates_to_keep = unique_dates[:max(1, train_idx - self.purge_window)]
        train_df = clean[clean["_dt"].isin(train_dates_to_keep)].copy()

        # 2. Validation Set
        val_dates = unique_dates[train_idx:val_idx]
        # Purge the end of validation set before the test set
        val_dates_to_keep = val_dates[:max(1, len(val_dates) - self.purge_window)]
        val_df = clean[clean["_dt"].isin(val_dates_to_keep)].copy()

        # 3. Untouched Final Test Set
        test_dates = unique_dates[val_idx:]
        test_df = clean[clean["_dt"].isin(test_dates)].copy()

        metadata = {
            "total_samples": len(clean),
            "unique_dates": n_dates,
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "train_date_range": [str(train_df["_dt"].min().date()), str(train_df["_dt"].max().date())],
            "val_date_range": [str(val_df["_dt"].min().date()), str(val_df["_dt"].max().date())],
            "test_date_range": [str(test_df["_dt"].min().date()), str(test_df["_dt"].max().date())],
            "purge_window_days": self.purge_window
        }

        # Drop internal sorting helper
        train_df = train_df.drop(columns=["_dt"])
        val_df = val_df.drop(columns=["_dt"])
        test_df = test_df.drop(columns=["_dt"])

        logger.info(
            "WalkForward split completed: Train=%d (%s to %s), Val=%d (%s to %s), Test=%d (%s to %s)",
            len(train_df), metadata["train_date_range"][0], metadata["train_date_range"][1],
            len(val_df), metadata["val_date_range"][0], metadata["val_date_range"][1],
            len(test_df), metadata["test_date_range"][0], metadata["test_date_range"][1]
        )

        return train_df, val_df, test_df, metadata

    def split_purged_chronological(
        self,
        df: pd.DataFrame,
        date_col: str = "trading_date",
        target_end_col: str = "target_end_date",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Synchronized chronological Train/Val/Test split with strict target-window purging & embargo.

        Guarantees:
        1. Every observation in Train has both `date < val_start` AND `target_end_date < val_start`
           (plus an extra `embargo_days` trading-session buffer).
        2. Every observation in Val has both `date < test_start` AND `target_end_date < test_start`
           (plus an extra `embargo_days` trading-session buffer).
        3. Final Test set is strictly chronological and untouched.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty.")

        work = df.copy()
        work["_dt"] = pd.to_datetime(work[date_col])
        has_target_end = target_end_col in work.columns
        if has_target_end:
            work["_end_dt"] = pd.to_datetime(work[target_end_col])

        unique_dates = sorted(work["_dt"].unique())
        n_dates = len(unique_dates)
        if n_dates < 80:
            raise ValueError(
                f"Insufficient unique trading sessions ({n_dates} < 80) for purged train/val/test split."
            )

        train_boundary_idx = int(n_dates * self.train_ratio)
        val_boundary_idx = int(n_dates * (self.train_ratio + self.val_ratio))

        val_start_date = unique_dates[train_boundary_idx]
        test_start_date = unique_dates[val_boundary_idx]

        # Enforce trading-session index purge + embargo
        total_gap = self.purge_window + self.embargo_days
        train_last_allowed_idx = max(0, train_boundary_idx - total_gap - 1)
        train_last_allowed_date = unique_dates[train_last_allowed_idx]

        val_last_allowed_idx = max(train_boundary_idx, val_boundary_idx - total_gap - 1)
        val_last_allowed_date = unique_dates[val_last_allowed_idx]

        train_mask = work["_dt"] <= train_last_allowed_date
        if has_target_end:
            train_mask = train_mask & (work["_end_dt"] < val_start_date)

        val_mask = (work["_dt"] >= val_start_date) & (work["_dt"] <= val_last_allowed_date)
        if has_target_end:
            val_mask = val_mask & (work["_end_dt"] < test_start_date)

        test_mask = work["_dt"] >= test_start_date

        train_df = work[train_mask].copy()
        val_df = work[val_mask].copy()
        test_df = work[test_mask].copy()

        if train_df.empty or val_df.empty or test_df.empty:
            raise ValueError(
                f"Purged split produced empty partition: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
            )

        # Formal leakage verification assertions
        assert train_df["_dt"].max() < val_df["_dt"].min(), "Train/Val date overlap!"
        assert val_df["_dt"].max() < test_df["_dt"].min(), "Val/Test date overlap!"
        if has_target_end:
            assert train_df["_end_dt"].max() < val_df["_dt"].min(), "Train target window overlaps Val!"
            assert val_df["_end_dt"].max() < test_df["_dt"].min(), "Val target window overlaps Test!"

        purged_train_val = int(((work["_dt"] < val_start_date) & (~train_mask)).sum())
        purged_val_test = int(((work["_dt"] >= val_start_date) & (work["_dt"] < test_start_date) & (~val_mask)).sum())

        metadata = {
            "total_input_samples": int(len(work)),
            "unique_trading_dates": int(n_dates),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "purged_train_to_val_samples": purged_train_val,
            "purged_val_to_test_samples": purged_val_test,
            "purge_window_sessions": int(self.purge_window),
            "embargo_sessions": int(self.embargo_days),
            "train_date_range": [str(train_df["_dt"].min().date()), str(train_df["_dt"].max().date())],
            "train_max_target_end_date": str(train_df["_end_dt"].max().date()) if has_target_end else None,
            "val_date_range": [str(val_df["_dt"].min().date()), str(val_df["_dt"].max().date())],
            "val_max_target_end_date": str(val_df["_end_dt"].max().date()) if has_target_end else None,
            "test_date_range": [str(test_df["_dt"].min().date()), str(test_df["_dt"].max().date())],
            "test_max_target_end_date": str(test_df["_end_dt"].max().date()) if has_target_end else None,
            "zero_overlap_verified": True,
        }

        drop_cols = ["_dt"] + (["_end_dt"] if has_target_end else [])
        return (
            train_df.drop(columns=drop_cols).reset_index(drop=True),
            val_df.drop(columns=drop_cols).reset_index(drop=True),
            test_df.drop(columns=drop_cols).reset_index(drop=True),
            metadata,
        )

    def generate_expanding_folds(
        self,
        df: pd.DataFrame,
        n_folds: int = 4,
        min_train_fraction: float = 0.40,
        date_col: str = "trading_date",
        target_end_col: str = "target_end_date",
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]]:
        """Generate expanding-window purged walk-forward folds across chronological time.

        Each fold expands the training window forward while strictly purging all training
        rows whose 20-session forward label window overlaps the fold's evaluation window.
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        work = df.copy()
        work["_dt"] = pd.to_datetime(work[date_col])
        has_target_end = target_end_col in work.columns
        if has_target_end:
            work["_end_dt"] = pd.to_datetime(work[target_end_col])

        unique_dates = sorted(work["_dt"].unique())
        n_dates = len(unique_dates)
        start_eval_idx = int(n_dates * min_train_fraction)
        remaining = n_dates - start_eval_idx
        fold_size = max(1, remaining // n_folds)
        total_gap = self.purge_window + self.embargo_days

        folds: List[Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]] = []
        drop_cols = ["_dt"] + (["_end_dt"] if has_target_end else [])

        for fold_idx in range(n_folds):
            eval_start_idx = start_eval_idx + fold_idx * fold_size
            eval_end_idx = (
                n_dates if fold_idx == (n_folds - 1) else min(n_dates, eval_start_idx + fold_size)
            )
            if eval_start_idx >= n_dates or eval_start_idx <= total_gap:
                continue

            eval_start_date = unique_dates[eval_start_idx]
            eval_end_date = unique_dates[eval_end_idx - 1]
            train_last_idx = max(0, eval_start_idx - total_gap - 1)
            train_last_date = unique_dates[train_last_idx]

            tr_mask = work["_dt"] <= train_last_date
            if has_target_end:
                tr_mask = tr_mask & (work["_end_dt"] < eval_start_date)
            ev_mask = (work["_dt"] >= eval_start_date) & (work["_dt"] <= eval_end_date)

            tr_df = work[tr_mask].copy()
            ev_df = work[ev_mask].copy()
            if tr_df.empty or ev_df.empty:
                continue

            assert tr_df["_dt"].max() < ev_df["_dt"].min(), f"Fold {fold_idx+1} date overlap!"
            if has_target_end:
                assert tr_df["_end_dt"].max() < ev_df["_dt"].min(), f"Fold {fold_idx+1} label window overlap!"

            meta = {
                "fold": fold_idx + 1,
                "train_samples": int(len(tr_df)),
                "eval_samples": int(len(ev_df)),
                "purged_samples": int(((work["_dt"] < eval_start_date) & (~tr_mask)).sum()),
                "train_date_range": [str(tr_df["_dt"].min().date()), str(tr_df["_dt"].max().date())],
                "train_max_target_end_date": str(tr_df["_end_dt"].max().date()) if has_target_end else None,
                "eval_date_range": [str(ev_df["_dt"].min().date()), str(ev_df["_dt"].max().date())],
                "zero_overlap_verified": True,
            }
            folds.append(
                (
                    tr_df.drop(columns=drop_cols).reset_index(drop=True),
                    ev_df.drop(columns=drop_cols).reset_index(drop=True),
                    meta,
                )
            )

        return folds
