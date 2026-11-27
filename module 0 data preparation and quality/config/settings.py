"""Centralized configuration for Module 0: Data Preparation & Quality Assurance.

Enforces strict isolation:
- All external repository files and databases are accessed strictly READ-ONLY.
- All manifests, staging files, cleaned versioned datasets, quarantines, features,
  metrics, and reports are written ONLY inside `module 0 data preparation and quality/artifacts/`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

MODULE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODULE_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent


@dataclass(frozen=True)
class Module0Settings:
    module_root: Path = MODULE_ROOT
    repo_root: Path = REPO_ROOT
    workspace_root: Path = WORKSPACE_ROOT

    # Default output dataset version (immutable once written unless explicitly incremented)
    dataset_version: str = "v1.0.0"
    transformation_version: str = "module0_pipeline_v1"

    # Artifact directories strictly inside Module 0
    artifacts_dir: Path = MODULE_ROOT / "artifacts"
    raw_manifests_dir: Path = MODULE_ROOT / "artifacts" / "raw_manifests"
    staging_dir: Path = MODULE_ROOT / "artifacts" / "staging"
    cleaned_dir: Path = MODULE_ROOT / "artifacts" / "cleaned"
    quarantined_dir: Path = MODULE_ROOT / "artifacts" / "quarantined"
    features_dir: Path = MODULE_ROOT / "artifacts" / "features"
    metrics_dir: Path = MODULE_ROOT / "artifacts" / "metrics"
    reports_dir: Path = MODULE_ROOT / "artifacts" / "reports"

    # Read-only external roots
    psx_all_data_dir: Path = WORKSPACE_ROOT / "psx all data"
    news_data_dir: Path = WORKSPACE_ROOT / "news data"
    investopak_dir: Path = REPO_ROOT / "InvestOPak"
    module1_dir: Path = REPO_ROOT / "module 1 technical and fundamental"
    module2_dir: Path = REPO_ROOT / "module 2 news sentiment analysis"
    sqlite_db_path: Path = REPO_ROOT / "InvestOPak" / "backend" / "investopak.db"
    env_file_path: Path = REPO_ROOT / "InvestOPak" / ".env"

    # PSX market calendar & timezone (Pakistan Standard Time, UTC+05:00)
    timezone_name: str = "Asia/Karachi"
    utc_offset: str = "+05:00"
    psx_market_open_pkt: str = "09:30:00"
    psx_market_close_pkt: str = "15:30:00"

    # Anomaly thresholds (used for CLASSIFICATION, never blind deletion)
    market_daily_return_flag_pct: float = 0.15       # >15% daily jump exceeds standard PSX circuit breaker -> review/corporate action check
    market_extreme_return_error_pct: float = 2.00    # >200% single-day jump without corporate action -> SUSPECTED_ERROR
    market_volume_spike_ratio: float = 20.0          # >20x 20-day median volume -> NEEDS_REVIEW / VERIFIED_VALID
    fundamental_balance_sheet_tol_pct: float = 0.02  # 2% tolerance on Assets ≈ Liabilities + Equity
    news_near_dup_jaccard: float = 0.80

    def ensure_artifact_dirs(self) -> None:
        for d in (
            self.artifacts_dir,
            self.raw_manifests_dir,
            self.staging_dir,
            self.cleaned_dir,
            self.quarantined_dir,
            self.features_dir,
            self.metrics_dir,
            self.reports_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def version_dir(self, base: Path, version: Optional[str] = None) -> Path:
        return base / (version or self.dataset_version)

    def read_postgres_url(self) -> Optional[str]:
        env_val = os.environ.get("DATABASE_URL")
        if env_val:
            return env_val.replace("postgresql+psycopg2://", "postgresql://")
        if self.env_file_path.exists():
            try:
                for line in self.env_file_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s.startswith("DATABASE_URL="):
                        val = s.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val.replace("postgresql+psycopg2://", "postgresql://")
            except OSError:
                return None
        return None

    def key_source_paths(self) -> Dict[str, Path]:
        """Curated map of major read-only dataset paths discovered in the repository."""
        p = self.psx_all_data_dir
        paths = {
            # Category A: Market
            "stock_prices_clean": p / "1_market_and_prices" / "stock_prices_clean.csv",
            "stock_price_history_gz": p / "1_market_and_prices" / "stock_price_history.csv.gz",
            "kse100_stocks_historical": p / "1_market_and_prices" / "kse100_stocks_historical_2002_2026.csv",
            "market_indices_clean": p / "1_market_and_prices" / "market_indices_clean.csv",
            "kse100_index_history": p / "1_market_and_prices" / "kse100_index_history_2002_2026.csv",
            "sarmaaya_all_historical": p / "1_market_and_prices" / "Sarmaaya_All_Historical_Data.csv",
            "individual_stocks_dir": p / "1_market_and_prices" / "individual_stocks_history",
            "yearly_market_dumps_dir": p / "1_market_and_prices" / "yearly_market_dumps",
            "pypsx_ohlcv_dir": p / "1_market_and_prices" / "pypsx_ohlcv",
            "corporate_payouts_clean": p / "4_corporate_payouts" / "corporate_payouts_clean.csv",
            "kse100_corporate_payouts": p / "4_corporate_payouts" / "kse100_corporate_payouts_2001_2026.csv",
            "corporate_actions_master": p / "4_corporate_payouts" / "corporate_actions_master.csv",
            # Category B: Technical
            "psx_technical_indicators": p / "2_technical_indicators" / "psx_technical_indicators_dataset.csv",
            # Category C: Fundamentals
            "kse100_fundamentals_historical": p / "3_fundamentals_and_financials" / "kse100_fundamentals_historical_2005_2026.csv",
            "company_financials_clean": p / "3_fundamentals_and_financials" / "company_financials_clean.csv",
            "financial_statements_audited": p / "3_fundamentals_and_financials" / "financial_statements_audited_timestamps.csv",
            "financial_statements_master": p / "3_fundamentals_and_financials" / "financial_statements_master.csv",
            "kse100_financial_ratios": p / "3_fundamentals_and_financials" / "kse100_financial_ratios.csv",
            "kse100_fundamentals_annual": p / "3_fundamentals_and_financials" / "kse100_fundamentals_annual.csv",
            "kse100_fundamentals_quarterly": p / "3_fundamentals_and_financials" / "kse100_fundamentals_quarterly.csv",
            "sarmaya_daily_universe": p / "3_fundamentals_and_financials" / "sarmaya_daily_universe.parquet",
            # Category D: News
            "master_news_corpus": p / "7_news_and_sentiment" / "master_news_corpus_complete.csv",
            "news_articles_clean": p / "7_news_and_sentiment" / "news_articles_clean.csv",
            "financial_news": p / "7_news_and_sentiment" / "financial_news.csv",
            "financial_news_historical": p / "7_news_and_sentiment" / "financial_news_historical_2002_2026.csv",
            "live_news_cache": p / "7_news_and_sentiment" / "live_news_cache.json",
            # Category E: Company Metadata
            "companies_clean": p / "8_companies_metadata" / "companies_clean.csv",
            "psx_companies_directory": p / "8_companies_metadata" / "psx_companies_directory.csv",
            "kse100_constituents": p / "8_companies_metadata" / "kse100_constituents.csv",
            "stock_sectors": p / "7_news_and_sentiment" / "stock_sectors.json",
            "sarmaya_company_profiles_dir": p / "3_fundamentals_and_financials" / "sarmaya_company_profiles",
            # Category F: Existing Derived
            "v3_verified_universe": p / "2_technical_indicators" / "v3_verified_universe_dataset.parquet",
            "combined_universe": p / "2_technical_indicators" / "combined_universe_dataset.parquet",
            "module2_processed_news": self.module2_dir / "artifacts" / "processed_data" / "processed_articles.parquet",
            "frontend_market_data": self.investopak_dir / "frontend" / "data" / "market_data.json",
            "poc_results": self.investopak_dir / "frontend" / "poc_results.json",
            "metric_comparison_results": self.investopak_dir / "frontend" / "metric_comparison_results.json",
            "corporate_announcements_clean": p / "5_corporate_announcements" / "corporate_announcements_clean.csv",
        }
        return {k: v for k, v in paths.items() if v.exists()}


_SETTINGS: Optional[Module0Settings] = None


def get_settings() -> Module0Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Module0Settings()
        _SETTINGS.ensure_artifact_dirs()
    return _SETTINGS
