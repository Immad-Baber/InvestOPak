"""Feature Quality Validator (Section 11)."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd


def validate_feature_table(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    key_cols: Sequence[str],
    table_name: str,
) -> Dict[str, Any]:
    if df.empty:
        return {"table_name": table_name, "passed": False, "row_count": 0, "issues": ["Empty feature table"]}

    present = [c for c in feature_cols if c in df.columns]
    dup_keys = int(df.duplicated(subset=list(key_cols)).sum()) if all(k in df.columns for k in key_cols) else 0

    inf_by_col: Dict[str, int] = {}
    missing_pct_by_col: Dict[str, float] = {}
    for c in present:
        s = pd.to_numeric(df[c], errors="coerce")
        n_inf = int(np.isinf(s.to_numpy(dtype=float, na_value=0.0)).sum())
        if n_inf > 0:
            inf_by_col[c] = n_inf
        missing_pct_by_col[c] = round(float(s.isna().mean() * 100.0), 2)

    issues = []
    if dup_keys > 0:
        issues.append(f"{dup_keys} duplicate feature key rows on {list(key_cols)}")
    if inf_by_col:
        issues.append(f"Infinite values found in columns: {inf_by_col}")

    return {
        "table_name": table_name,
        "passed": len(issues) == 0,
        "row_count": int(len(df)),
        "feature_columns_validated": len(present),
        "duplicate_key_rows": dup_keys,
        "infinite_value_columns": inf_by_col,
        "missing_pct_by_column": missing_pct_by_col,
        "mean_missing_pct": round(float(np.mean(list(missing_pct_by_col.values()))), 2) if missing_pct_by_col else 0.0,
        "issues": issues,
    }
