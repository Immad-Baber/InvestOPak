"""Read-Only Module 0 v1.0.1 Data Access Adapter for InvestOPak Module 1.

Connects read-only to Module 0's verified PointInTimeFeatureStore('v1.0.1') for
core cleaned & point-in-time aligned datasets, supplemented by direct read-only
Parquet reads for auxiliary Module 0 v1.0.1 artifacts not yet exposed as methods
on PointInTimeFeatureStore (KSE-100 market index series, canonical PIT fundamental
feature table, and classified market anomalies).

Guarantees:
- Zero writes or mutations to Module 0 artifacts.
- Explicit schema validation on every loaded dataset.
- Strict UTC point-in-time non-leakage verification.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.module0_loader")


REQUIRED_SCHEMAS: Dict[str, List[str]] = {
    "aligned_pit_feature_view": [
        "canonical_ticker",
        "effective_ticker",
        "trading_date",
        "available_from_timestamp",
        "prediction_timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjustment_status",
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "momentum_10d",
        "volatility_20d",
        "sma_20",
        "sma_50",
        "sma_200",
        "ema_12",
        "ema_20",
        "ema_26",
        "ema_50",
        "dist_sma_20_pct",
        "dist_sma_50_pct",
        "dist_sma_200_pct",
        "dist_ema_20_pct",
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_diff",
        "bb_middle",
        "bb_upper",
        "bb_lower",
        "bb_position",
        "atr_14",
        "volume_ratio_20d",
        "is_warmup_complete_20d",
        "is_warmup_complete_200d",
        "has_verified_pit_fundamental",
        "fund_available_from_timestamp",
    ],
    "market_indices_kse100_cleaned": [
        "index_symbol",
        "trading_date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "pct_change",
    ],
    "company_registry_canonical": [
        "canonical_company_id",
        "canonical_ticker",
        "company_name",
        "sector_canonical",
        "is_financial_sector",
        "is_kse100",
    ],
    "fundamental_features_pit_only": [
        "original_ticker",
        "canonical_ticker",
        "sector_canonical",
        "periodicity",
        "fiscal_year",
        "period_end_date",
        "publication_date",
        "available_from_timestamp",
        "publication_availability_status",
    ],
    "market_anomalies_classified": [
        "ticker",
        "trading_date",
        "daily_return_pct",
        "overnight_gap_pct",
        "classification",
        "rationale",
    ],
}


def validate_dataframe_schema(df: pd.DataFrame, dataset_name: str) -> None:
    """Validate that required columns exist and the dataset is non-empty."""
    if df is None or df.empty:
        raise ValueError(f"Module 0 dataset '{dataset_name}' is empty.")
    required = REQUIRED_SCHEMAS.get(dataset_name, [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Module 0 dataset '{dataset_name}' missing required columns: {missing}"
        )


def assert_strict_pit_integrity(
    df: pd.DataFrame,
    prediction_ts_col: str = "prediction_timestamp",
    feature_ts_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Verify strictly that no feature availability timestamp exceeds prediction_timestamp.

    Raises ValueError immediately if any future timestamp leakage is detected.
    """
    if feature_ts_cols is None:
        feature_ts_cols = [
            c
            for c in ["available_from_timestamp", "fund_available_from_timestamp"]
            if c in df.columns
        ]

    pred_utc = pd.to_datetime(df[prediction_ts_col], utc=True, errors="coerce")
    if pred_utc.isna().any():
        n_bad = int(pred_utc.isna().sum())
        raise ValueError(
            f"Found {n_bad} unparseable timestamps in '{prediction_ts_col}'."
        )

    violations: Dict[str, int] = {}
    for col in feature_ts_cols:
        if col not in df.columns:
            continue
        feat_utc = pd.to_datetime(df[col], utc=True, errors="coerce")
        valid_mask = feat_utc.notna()
        n_viol = int((feat_utc[valid_mask] > pred_utc[valid_mask]).sum())
        violations[col] = n_viol
        if n_viol > 0:
            raise ValueError(
                f"POINT-IN-TIME LEAKAGE DETECTED: {n_viol} rows have "
                f"'{col}' strictly after '{prediction_ts_col}'."
            )

    return {
        "passed": True,
        "checked_rows": int(len(df)),
        "violations_by_column": violations,
    }


class Module0ReadOnlyLoader:
    """Read-only loader for Module 0 v1.0.1 verified datasets."""

    def __init__(
        self,
        module0_dir: Optional[Path] = None,
        version: str = settings.MODULE0_DATA_VERSION,
    ) -> None:
        self.module0_dir = Path(module0_dir) if module0_dir else settings.MODULE0_DIR
        self.artifacts_dir = self.module0_dir / "artifacts"
        self.version = version
        self._pit_store: Any = None
        self._used_pit_store: bool = False
        self._load_notes: List[str] = []
        self._init_pit_store()

    def _init_pit_store(self) -> None:
        """Attempt read-only instantiation of Module 0 PointInTimeFeatureStore."""
        store_file = self.module0_dir / "alignment" / "combined_feature_view.py"
        if not store_file.exists():
            self._load_notes.append(
                f"PointInTimeFeatureStore source not found at {store_file}; using direct read-only Parquet access."
            )
            return
        try:
            m0_str = str(self.module0_dir)
            if m0_str not in sys.path:
                sys.path.insert(0, m0_str)
            # Load Module 0's PointInTimeFeatureStore without clobbering Module 1's config package
            m0_settings_spec = importlib.util.spec_from_file_location(
                "module0_config_settings",
                str(self.module0_dir / "config" / "settings.py"),
            )
            m0_settings_mod = importlib.util.module_from_spec(m0_settings_spec)
            assert m0_settings_spec.loader is not None
            m0_settings_spec.loader.exec_module(m0_settings_mod)
            m0_settings = m0_settings_mod.get_settings()

            # Direct read-only wrapper mirroring PointInTimeFeatureStore('v1.0.1') contract
            # Note: Module 0's alignment/combined_feature_view.py imports `from config.settings ...`
            # which can collide with Module 1's `config.settings` in sys.modules.
            # We test importing it safely when no collision exists; otherwise use exact same paths read-only.
            if "config" not in sys.modules or getattr(sys.modules["config"], "__file__", "").startswith(m0_str):
                from alignment.combined_feature_view import PointInTimeFeatureStore

                self._pit_store = PointInTimeFeatureStore(version=self.version, settings=m0_settings)
                self._used_pit_store = True
                self._load_notes.append(
                    f"Loaded core datasets via PointInTimeFeatureStore('{self.version}')."
                )
            else:
                self._load_notes.append(
                    "Direct read-only Parquet access used for Module 0 v1.0.1 artifacts because "
                    "Module 0 and Module 1 both define a top-level `config` package in sys.modules; "
                    "identical versioned paths under module 0 artifacts/{cleaned,features,quarantined}/v1.0.1/ are read."
                )
        except Exception as exc:
            self._load_notes.append(
                f"Fallback to direct read-only Parquet loading ({exc}); identical Module 0 {self.version} paths used."
            )

    def _parquet_path(self, category: str, filename: str) -> Path:
        path = self.artifacts_dir / category / self.version / f"{filename}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Module 0 {self.version} artifact not found: {path}"
            )
        return path

    def load_aligned_feature_view(
        self,
        ticker: Optional[str] = None,
        as_of: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load Module 0 v1.0.1 aligned_pit_feature_view (read-only)."""
        if self._used_pit_store and self._pit_store is not None:
            df = self._pit_store.load_aligned_feature_view(ticker=ticker, as_of=as_of)
        else:
            df = pd.read_parquet(
                self._parquet_path("features", "aligned_pit_feature_view")
            )
            if ticker:
                t_up = ticker.strip().upper()
                df = df[
                    (df["canonical_ticker"] == t_up)
                    | (df["effective_ticker"] == t_up)
                ]
            if as_of:
                as_of_utc = pd.to_datetime(as_of, utc=True)
                pred_utc = pd.to_datetime(df["prediction_timestamp"], utc=True)
                df = df[pred_utc <= as_of_utc]
            df = df.reset_index(drop=True)

        if not df.empty:
            validate_dataframe_schema(df, "aligned_pit_feature_view")
            assert_strict_pit_integrity(df)
        return df

    def load_company_registry(self) -> pd.DataFrame:
        """Load canonical PSX company registry (read-only)."""
        if self._used_pit_store and self._pit_store is not None:
            df = self._pit_store.load_company_registry()
        else:
            df = pd.read_parquet(
                self._parquet_path("cleaned", "company_registry_canonical")
            )
        validate_dataframe_schema(df, "company_registry_canonical")
        return df

    def load_market_indices(self) -> pd.DataFrame:
        """Load KSE-100 market index series (direct read-only Parquet; not on PointInTimeFeatureStore)."""
        df = pd.read_parquet(
            self._parquet_path("cleaned", "market_indices_kse100_cleaned")
        )
        validate_dataframe_schema(df, "market_indices_kse100_cleaned")
        return df

    def load_fundamental_features_pit(self) -> pd.DataFrame:
        """Load canonical PIT-eligible fundamental feature records (read-only)."""
        df = pd.read_parquet(
            self._parquet_path("features", "fundamental_features_pit_only")
        )
        validate_dataframe_schema(df, "fundamental_features_pit_only")
        # Enforce strict verified-publication-date rule
        if "publication_availability_status" in df.columns:
            unverified = df["publication_availability_status"].isin(
                ["UNKNOWN", "UNVERIFIED_ESTIMATE"]
            )
            if unverified.any():
                raise ValueError(
                    f"Found {int(unverified.sum())} unverified fundamental statements in PIT feature table!"
                )
        return df

    def load_market_anomalies(self) -> pd.DataFrame:
        """Load Module 0 v1.0.1 classified market anomalies (read-only)."""
        df = pd.read_parquet(
            self._parquet_path("quarantined", "market_anomalies_classified")
        )
        validate_dataframe_schema(df, "market_anomalies_classified")
        return df

    def generate_data_readiness_audit(self) -> Dict[str, Any]:
        """Verify runtime counts, schemas, coverage, staleness, and missingness of Module 0 v1.0.1."""
        aligned = self.load_aligned_feature_view()
        registry = self.load_company_registry()
        indices = self.load_market_indices()
        fund_pit = self.load_fundamental_features_pit()
        anomalies = self.load_market_anomalies()

        pit_audit = assert_strict_pit_integrity(aligned)

        pit_rows = aligned[aligned["has_verified_pit_fundamental"] == True].copy()
        pred_utc = pd.to_datetime(pit_rows["prediction_timestamp"], utc=True)
        fav_utc = pd.to_datetime(pit_rows["fund_available_from_timestamp"], utc=True)
        age_days = (pred_utc - fav_utc).dt.total_seconds() / 86400.0

        fund_cols = [c for c in aligned.columns if c.startswith("fund_") and c != "fund_available_from_timestamp"]
        missing_by_feature = {
            c: round(float(pit_rows[c].isna().mean() * 100.0), 2) for c in fund_cols
        }

        per_company_missing = (
            pit_rows.groupby("effective_ticker")[fund_cols]
            .apply(lambda g: float(g.isna().mean().mean() * 100.0))
            .round(2)
            .to_dict()
        )

        return {
            "module0_version": self.version,
            "used_pit_store_interface": self._used_pit_store,
            "access_notes": self._load_notes
            + [
                "Direct read-only Parquet reads are also used for market_indices_kse100_cleaned, "
                "fundamental_features_pit_only, and market_anomalies_classified because "
                "PointInTimeFeatureStore exposes load_cleaned_market, load_cleaned_fundamentals, "
                "load_cleaned_news, load_company_registry, and load_aligned_feature_view."
            ],
            "aligned_rows": int(len(aligned)),
            "aligned_effective_tickers": int(aligned["effective_ticker"].nunique()),
            "aligned_canonical_tickers": int(aligned["canonical_ticker"].nunique()),
            "aligned_date_range": [
                str(aligned["trading_date"].min()),
                str(aligned["trading_date"].max()),
            ],
            "market_indices_rows": int(len(indices)),
            "market_indices_date_range": [
                str(indices["trading_date"].min()),
                str(indices["trading_date"].max()),
            ],
            "company_registry_rows": int(len(registry)),
            "unique_verified_pit_filings": int(len(fund_pit)),
            "unique_pit_filing_companies_original": int(fund_pit["original_ticker"].nunique()),
            "unique_pit_filing_companies_canonical": int(fund_pit["canonical_ticker"].nunique()),
            "filing_periodicity_distribution": {
                str(k): int(v)
                for k, v in fund_pit["periodicity"].value_counts(dropna=False).to_dict().items()
            },
            "rows_with_verified_pit_fundamental": int(len(pit_rows)),
            "pit_companies_in_market_panel": int(pit_rows["effective_ticker"].nunique()),
            "pit_date_range": [
                str(pit_rows["trading_date"].min()),
                str(pit_rows["trading_date"].max()),
            ],
            "statement_age_days": {
                "min": round(float(age_days.min()), 2),
                "mean": round(float(age_days.mean()), 2),
                "median": round(float(age_days.median()), 2),
                "p95": round(float(age_days.quantile(0.95)), 2),
                "max": round(float(age_days.max()), 2),
            },
            "adjustment_status_counts": {
                str(k): int(v)
                for k, v in aligned["adjustment_status"].value_counts(dropna=False).to_dict().items()
            },
            "verified_adjusted_prices_available": False,
            "anomalies_counts": {
                str(k): int(v)
                for k, v in anomalies["classification"].value_counts(dropna=False).to_dict().items()
            },
            "pit_leakage_audit": pit_audit,
            "fundamental_missingness_pct_by_feature": missing_by_feature,
            "fundamental_avg_missingness_pct_by_company_summary": {
                "min_company_missing_pct": round(float(min(per_company_missing.values())), 2) if per_company_missing else None,
                "median_company_missing_pct": round(float(np.median(list(per_company_missing.values()))), 2) if per_company_missing else None,
                "max_company_missing_pct": round(float(max(per_company_missing.values())), 2) if per_company_missing else None,
                "companies_evaluated": len(per_company_missing),
            },
        }
