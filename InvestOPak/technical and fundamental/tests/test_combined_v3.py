"""Isolated Verification Tests for combined_v3 Experiment Safeguards & Artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from combined_v3.document_events import DOCUMENT_EVENT_FEATURES_V3, attach_pit_document_event_features
from combined_v3.temporal_validation import build_nested_expanding_folds, date_block_bootstrap_ci


def test_document_events_zero_same_day_leakage(tmp_path: Path):
    """Verify announcements posted on day D are NEVER visible on day D (strictly +1 day lag)."""
    ann_csv = tmp_path / "ann.csv"
    pd.DataFrame(
        [
            {
                "symbol": "OGDC",
                "posting_date": "2025-05-10",
                "category": "Earnings Announcements",
                "title": "Financial Results for the Quarter Ended March 31, 2025",
                "announcement_id": "A1",
                "document_url": "",
                "attachment_url": "",
            }
        ]
    ).to_csv(ann_csv, index=False)

    panel = pd.DataFrame(
        [
            {"canonical_ticker": "OGDC", "trading_date": "2025-05-09"},
            {"canonical_ticker": "OGDC", "trading_date": "2025-05-10"},  # Same day -> MUST NOT see A1
            {"canonical_ticker": "OGDC", "trading_date": "2025-05-11"},  # Next day -> MUST see A1 (age=1.0d)
        ]
    )
    out, stats = attach_pit_document_event_features(panel, ann_csv)
    assert stats["available"] is True
    assert out.loc[0, "doc_events_30d"] == 0.0
    assert out.loc[1, "doc_events_30d"] == 0.0  # Zero same-day intraday leakage!
    assert out.loc[2, "doc_events_30d"] == 1.0
    assert out.loc[2, "doc_earnings_events_30d"] == 1.0
    assert out.loc[2, "doc_days_since_last_event"] == 1.0


def test_nested_temporal_folds_strict_purging():
    """Verify nested outer and inner temporal boundaries enforce target_end_date < eval_start."""
    dates = pd.bdate_range("2021-01-04", periods=500)
    rows = []
    for i in range(len(dates) - 20):
        rows.append(
            {
                "effective_ticker": "AAA",
                "trading_date": dates[i].strftime("%Y-%m-%d"),
                "target_end_date": dates[i + 20].strftime("%Y-%m-%d"),
                "target_direction_code": i % 3,
            }
        )
    df = pd.DataFrame(rows)
    folds = build_nested_expanding_folds(df, n_outer_folds=4, purge_sessions=20, embargo_sessions=5)
    assert len(folds) == 4
    for f in folds:
        assert pd.to_datetime(f.inner_train_df["target_end_date"]).max() < pd.to_datetime(f.inner_val_df["trading_date"]).min()
        assert pd.to_datetime(f.outer_train_df["target_end_date"]).max() < pd.to_datetime(f.outer_eval_df["trading_date"]).min()
        assert f.metadata["zero_overlap_verified"] is True


def test_date_block_bootstrap_ci_valid():
    dates = pd.Series(pd.bdate_range("2024-01-01", periods=200).strftime("%Y-%m-%d"))
    vals = np.linspace(0.3, 0.5, 200)
    ci = date_block_bootstrap_ci(dates, lambda idx: float(np.mean(vals[idx])), block_trading_days=20, n_bootstrap=200)
    assert ci["n_blocks"] == 10
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]


def test_combined_v3_artifacts_saved():
    out_dir = MODULE_DIR / "artifacts" / "combined_v3"
    for fname in ["config.json", "pdf_and_data_audit.json", "tuning_trials.json", "experiment_results.json", "REPORT.md"]:
        p = out_dir / fname
        assert p.exists(), f"Missing combined_v3 artifact: {p}"
    res = json.loads((out_dir / "experiment_results.json").read_text(encoding="utf-8"))
    assert "summary_experiment_table" in res and len(res["summary_experiment_table"]) >= 10
    assert "feature_group_ablations" in res and len(res["feature_group_ablations"]) == 8
    assert "selective_prediction" in res
