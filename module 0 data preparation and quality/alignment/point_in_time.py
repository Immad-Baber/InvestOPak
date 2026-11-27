"""Strict Point-in-Time (PIT) Alignment Engine & Training-Only Imputation (Sections 10 & 12).

Mandatory invariant:
    For every aligned record: `feature.available_from_timestamp <= prediction_timestamp`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def point_in_time_asof_join(
    base_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    entity_col: str,
    prediction_ts_col: str,
    feature_avail_ts_col: str,
    feature_value_cols: Sequence[str],
    prefix: str = "",
    tolerance_days: Optional[int] = None,
) -> pd.DataFrame:
    """Perform a strictly backward point-in-time merge_asof per entity with leakage assertion.

    Rows in `feature_df` with missing `feature_avail_ts_col` are automatically excluded
    so unverified-timing records can NEVER leak into historical training rows.
    """
    if base_df.empty:
        return base_df.copy()

    out = base_df.copy()
    out["_orig_idx"] = np.arange(len(out))
    out["_pred_ts_utc"] = pd.to_datetime(out[prediction_ts_col], errors="coerce", utc=True)

    avail_out_col = f"{prefix}available_from_timestamp" if prefix else "matched_feature_available_from"
    renamed_cols = {c: f"{prefix}{c}" for c in feature_value_cols}

    if feature_df.empty or feature_avail_ts_col not in feature_df.columns:
        out[avail_out_col] = pd.NaT
        for new_c in renamed_cols.values():
            out[new_c] = np.nan
        return out.drop(columns=["_orig_idx", "_pred_ts_utc"])

    valid_feat = feature_df.dropna(subset=[entity_col, feature_avail_ts_col]).copy()
    valid_feat["_feat_ts_utc"] = pd.to_datetime(valid_feat[feature_avail_ts_col], errors="coerce", utc=True)
    valid_feat = valid_feat.dropna(subset=["_feat_ts_utc"])
    if valid_feat.empty:
        out[avail_out_col] = pd.NaT
        for new_c in renamed_cols.values():
            out[new_c] = np.nan
        return out.drop(columns=["_orig_idx", "_pred_ts_utc"])

    # Keep only necessary columns and sort strictly ascending by timestamp as required by merge_asof
    keep_f = [entity_col, "_feat_ts_utc", feature_avail_ts_col] + [c for c in feature_value_cols if c in valid_feat.columns]
    valid_feat = valid_feat[keep_f].rename(columns={**renamed_cols, feature_avail_ts_col: avail_out_col})
    valid_feat = valid_feat.sort_values(["_feat_ts_utc", entity_col]).reset_index(drop=True)

    # Separate rows with valid prediction timestamp vs missing prediction timestamp
    has_ts = out["_pred_ts_utc"].notna()
    left_valid = out[has_ts].sort_values(["_pred_ts_utc", entity_col]).reset_index(drop=True)
    left_na = out[~has_ts].copy()

    tol = pd.Timedelta(days=tolerance_days) if tolerance_days is not None else None
    merged = pd.merge_asof(
        left_valid,
        valid_feat,
        left_on="_pred_ts_utc",
        right_on="_feat_ts_utc",
        by=entity_col,
        direction="backward",
        allow_exact_matches=True,
        tolerance=tol,
    )

    # Hard mathematical assertion: ZERO future leakage permitted
    leak_mask = merged["_feat_ts_utc"].notna() & (merged["_feat_ts_utc"] > merged["_pred_ts_utc"])
    if bool(leak_mask.any()):
        raise RuntimeError(f"CRITICAL POINT-IN-TIME LEAKAGE DETECTED: {int(leak_mask.sum())} rows violated available_from <= prediction_ts")

    if not left_na.empty:
        left_na[avail_out_col] = np.nan
        for new_c in renamed_cols.values():
            left_na[new_c] = np.nan
        merged = pd.concat([merged, left_na], ignore_index=True)

    merged = merged.sort_values("_orig_idx").drop(columns=["_orig_idx", "_pred_ts_utc", "_feat_ts_utc"], errors="ignore").reset_index(drop=True)
    return merged


def assert_zero_pit_leakage(
    aligned_df: pd.DataFrame,
    prediction_ts_col: str,
    feature_avail_ts_cols: Sequence[str],
) -> Dict[str, object]:
    """Audit an aligned feature table to guarantee no feature timestamp exceeds prediction_timestamp."""
    if aligned_df.empty:
        return {"passed": True, "checked_rows": 0, "violations_by_column": {}}

    pred_ts = pd.to_datetime(aligned_df[prediction_ts_col], errors="coerce", utc=True)
    violations: Dict[str, int] = {}
    for col in feature_avail_ts_cols:
        if col not in aligned_df.columns:
            continue
        f_ts = pd.to_datetime(aligned_df[col], errors="coerce", utc=True)
        bad = int((f_ts.notna() & pred_ts.notna() & (f_ts > pred_ts)).sum())
        violations[col] = bad

    return {
        "passed": all(v == 0 for v in violations.values()),
        "checked_rows": int(len(aligned_df)),
        "violations_by_column": violations,
    }


@dataclass
class TrainingOnlyImputer:
    """Leakage-free numeric imputer fitted STRICTLY on the chronological training split.

    Never computes statistics across the full dataset or validation/test partitions.
    Adds explicit `<col>_was_missing` indicator flags alongside imputed columns.
    """

    strategy: str = "median"
    add_missing_indicators: bool = True
    fill_values_: Dict[str, float] = field(default_factory=dict)
    fitted_columns_: List[str] = field(default_factory=list)
    is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame, columns: Sequence[str]) -> "TrainingOnlyImputer":
        if train_df.empty:
            raise ValueError("Cannot fit TrainingOnlyImputer on an empty training DataFrame.")
        self.fill_values_ = {}
        self.fitted_columns_ = []
        for col in columns:
            if col not in train_df.columns:
                continue
            s = pd.to_numeric(train_df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if s.empty:
                val = 0.0
            elif self.strategy == "mean":
                val = float(s.mean())
            else:
                val = float(s.median())
            self.fill_values_[col] = val
            self.fitted_columns_.append(col)
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("TrainingOnlyImputer must be fitted on the training partition before transform().")
        out = df.copy()
        for col in self.fitted_columns_:
            if col not in out.columns:
                continue
            s = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if self.add_missing_indicators:
                out[f"{col}_was_missing"] = s.isna().astype(int)
            out[col] = s.fillna(self.fill_values_[col])
        return out
