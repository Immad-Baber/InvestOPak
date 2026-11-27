"""Automated Test: Shadow Mode Parity between Production Service and Research Model."""
import numpy as np
import pandas as pd
import pytest

from InvestOPak_Fusion_v1.production.config import ARTIFACTS_DIR, FEATURE_NAMES, REPO_ROOT
from InvestOPak_Fusion_v1.production.model_artifact import ModelArtifact


def test_shadow_mode_parity_against_research_predictions():
    """Verify production model reproduces research baseline predictions on 2025 holdout."""
    pred_path = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "model_predictions_2023_2026.parquet"
    feat_path = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"

    if not pred_path.exists() or not feat_path.exists():
        pytest.skip("Research prediction artifacts not available.")

    preds_df = pd.read_parquet(pred_path)
    feats_df = pd.read_parquet(feat_path)

    # Filter to 2025 holdout and merge on exact keys to ensure observation alignment
    preds_2025 = preds_df[preds_df["year"] == 2025].head(250).copy()
    merged = pd.merge(
        preds_2025[["trading_date", "effective_ticker", "Model_1_Technical_Baseline_p0", "Model_1_Technical_Baseline_p1", "Model_1_Technical_Baseline_p2"]],
        feats_df[["trading_date", "effective_ticker"] + FEATURE_NAMES],
        on=["trading_date", "effective_ticker"],
    )

    sample_feats = merged[FEATURE_NAMES].fillna(0.0).values
    artifact = ModelArtifact.load(ARTIFACTS_DIR)
    prod_probs = artifact.predict_proba(sample_feats)

    # Compare research Model 1 probabilities with production model probabilities
    res_p0 = merged["Model_1_Technical_Baseline_p0"].values
    res_p1 = merged["Model_1_Technical_Baseline_p1"].values
    res_p2 = merged["Model_1_Technical_Baseline_p2"].values
    res_probs = np.column_stack([res_p0, res_p1, res_p2])

    # Check high correlation / near-identical probability distributions
    for c in range(3):
        corr = float(np.corrcoef(prod_probs[:, c], res_probs[:, c])[0, 1])
        assert corr > 0.85, f"Class {c} probability correlation too low ({corr:.4f})"
        mae = float(np.mean(np.abs(prod_probs[:, c] - res_probs[:, c])))
        assert mae < 0.05, f"Class {c} probability MAE too high ({mae:.4f})"
