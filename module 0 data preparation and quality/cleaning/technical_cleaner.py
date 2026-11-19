"""Category B — Technical Data Cleaner & Cross-Audit against Existing Technical Dataset."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd

from config.settings import Module0Settings, get_settings
from features.technical_features import TECHNICAL_FEATURE_COLUMNS, compute_clean_technical_features
from validation.technical_validator import audit_existing_technical_dataset, verify_no_future_price_leakage


def clean_and_validate_technicals(
    cleaned_ohlcv: pd.DataFrame,
    settings: Optional[Module0Settings] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Audit existing `psx_technical_indicators_dataset.csv` and produce leak-free Module 0 technical features."""
    settings = settings or get_settings()
    existing_path = settings.key_source_paths().get("psx_technical_indicators")

    existing_audit: Dict[str, Any] = {"available": False}
    if existing_path and existing_path.exists():
        ex_df = pd.read_csv(existing_path, low_memory=False)
        existing_audit = {"available": True, "source_file": str(existing_path), **audit_existing_technical_dataset(ex_df)}

    clean_tech = compute_clean_technical_features(cleaned_ohlcv)
    clean_audit = audit_existing_technical_dataset(clean_tech)

    # Run formal perturbation-based future-leakage test on the largest single ticker slice
    leakage_test: Dict[str, Any] = {"passed": False, "reason": "No ticker with >= 60 rows"}
    if not cleaned_ohlcv.empty:
        top_ticker = cleaned_ohlcv["effective_ticker"].value_counts().index[0]
        sample_g = cleaned_ohlcv[cleaned_ohlcv["effective_ticker"] == top_ticker].sort_values("trading_date").tail(260)
        if len(sample_g) >= 60:
            leakage_test = verify_no_future_price_leakage(
                sample_g, compute_clean_technical_features, TECHNICAL_FEATURE_COLUMNS
            )

    report = {
        "existing_technical_dataset_audit": existing_audit,
        "module0_recomputed_technical_audit": clean_audit,
        "perturbation_future_leakage_test": leakage_test,
        "feature_columns_count": len(TECHNICAL_FEATURE_COLUMNS),
        "rows_with_20d_warmup_complete": int(clean_tech["is_warmup_complete_20d"].sum()) if not clean_tech.empty else 0,
        "rows_with_200d_warmup_complete": int(clean_tech["is_warmup_complete_200d"].sum()) if not clean_tech.empty else 0,
    }
    return clean_tech, report
