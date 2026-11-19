"""Unit Tests for Multi-Source Data Collection and Improvement Pipeline."""
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from collectors.pypsx_collector import PyPSXCollector
from validation.corporate_action_adjustment import CorporateActionAdjuster
from validation.source_reconciliation import SourceReconciler
from models.model_registry import ModelRegistry
from config import settings


class TestDataExpansion:
    """Tests for multi-source data collection, reconciliation, and model v2."""

    def test_pypsx_collector_universe(self):
        collector = PyPSXCollector()
        ref = collector.collect_reference_universe()
        assert ref["symbols_count"] > 400
        assert "OGDC" in ref["symbols"]
        assert "DOL" in ref["symbols"]

    def test_corporate_action_split_adjustment(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        df = pd.DataFrame({
            "open": [100.0, 102.0, 52.0, 53.0, 54.0],
            "high": [105.0, 106.0, 55.0, 56.0, 57.0],
            "low": [98.0, 100.0, 50.0, 51.0, 52.0],
            "close": [102.0, 104.0, 53.0, 55.0, 56.0],
            "volume": [1000, 1200, 2400, 2500, 2600]
        }, index=dates)

        actions = [
            {"ex_date": "2024-01-03", "action_type": "split", "ratio": 2.0}
        ]

        df_adj = CorporateActionAdjuster.apply_adjustments(df, actions)

        assert "raw_close" in df_adj.columns
        assert df_adj["raw_close"].iloc[0] == 102.0
        # Pre-split close (102.0) adjusted by 1/2 = 51.0
        assert pytest.approx(df_adj["close"].iloc[0], 0.01) == 51.0
        # Post-split close unchanged
        assert df_adj["close"].iloc[2] == 53.0

    def test_improved_bundle_v2_persisted(self):
        reg = ModelRegistry(settings.ARTIFACTS_DIR / "trained_models")
        bundle_v2 = reg.load_bundle("combined_v2")
        assert bundle_v2 is not None
        assert bundle_v2.feature_names is not None
        assert len(bundle_v2.feature_names) == 36
        assert "metrics" in bundle_v2.metadata

    def test_integration_adapter_mode_switching(self):
        from api.integration_adapter import Module1IntegrationService
        service = Module1IntegrationService("combined_v2")
        
        # OGDC has authentic statements -> Combined mode
        res_ogdc = service.get_forecast("OGDC")
        assert res_ogdc["model_mode"] == "Combined Technical + Fundamental"
        assert res_ogdc["has_authentic_fundamentals"] is True
        assert res_ogdc["statements_on_file"] > 0

        # UCAPM has no authentic statements -> Technical-Only mode
        res_ucapm = service.get_forecast("UCAPM")
        assert res_ucapm["model_mode"] == "Technical-Only"
        assert res_ucapm["has_authentic_fundamentals"] is False
        assert res_ucapm["statements_on_file"] == 0
