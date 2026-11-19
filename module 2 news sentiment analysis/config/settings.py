"""Centralized configuration for Module 2: News Intelligence & Sentiment Analysis.

Strictly enforces read-only access to external repository datasets and saves all
outputs exclusively inside `module 2 news sentiment analysis/artifacts/`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


MODULE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODULE_ROOT.parent
WORKSPACE_ROOT = REPO_ROOT.parent


@dataclass(frozen=True)
class Module2Settings:
    """Immutable configuration object for Module 2."""

    module_root: Path = MODULE_ROOT
    repo_root: Path = REPO_ROOT
    workspace_root: Path = WORKSPACE_ROOT

    # Artifact directories (all writes restricted strictly to these paths)
    artifacts_dir: Path = MODULE_ROOT / "artifacts"
    models_dir: Path = MODULE_ROOT / "artifacts" / "models"
    processed_data_dir: Path = MODULE_ROOT / "artifacts" / "processed_data"
    metrics_dir: Path = MODULE_ROOT / "artifacts" / "metrics"
    reports_dir: Path = MODULE_ROOT / "artifacts" / "reports"
    labels_dir: Path = MODULE_ROOT / "artifacts" / "labels"

    # Read-only external data roots discovered in repository & workspace
    psx_all_data_dir: Path = WORKSPACE_ROOT / "psx all data"
    news_data_dir: Path = WORKSPACE_ROOT / "news data"
    investopak_dir: Path = REPO_ROOT / "InvestOPak"
    sqlite_db_path: Path = REPO_ROOT / "InvestOPak" / "backend" / "investopak.db"
    env_file_path: Path = REPO_ROOT / "InvestOPak" / ".env"

    # Timezone for Pakistan Stock Exchange (PKT, UTC+05:00)
    default_timezone: str = "Asia/Karachi"
    default_utc_offset: str = "+05:00"

    # Sentiment model configuration
    finbert_model_id: str = "ProsusAI/finbert"
    finbert_model_version: str = "finbert_prosusai_v1"
    multilingual_model_id: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
    multilingual_model_version: str = "xlm_roberta_multilingual_v1"
    lexicon_model_version: str = "psx_financial_lexicon_v1"

    # Inference & batch configuration
    max_seq_length: int = 256
    batch_size_cpu: int = 32
    batch_size_gpu: int = 64
    chunk_size: int = 500

    # Deduplication configuration
    near_duplicate_jaccard_threshold: float = 0.80
    near_duplicate_shingle_size: int = 4

    # Aggregation defaults
    aggregation_windows_days: List[int] = field(default_factory=lambda: [1, 7, 30])
    recency_half_life_days: float = 7.0
    relevance_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "PRIMARY": 1.0,
            "SECONDARY": 0.6,
            "INCIDENTAL": 0.25,
            "SECTOR_WIDE": 0.4,
            "MARKET_WIDE": 0.2,
        }
    )

    # Fine-tuning minimum verified label thresholds
    min_verified_labels_total: int = 300
    min_verified_labels_per_class: int = 50

    def ensure_artifact_dirs(self) -> None:
        """Create output directories strictly inside Module 2."""
        for d in (
            self.artifacts_dir,
            self.models_dir,
            self.processed_data_dir,
            self.metrics_dir,
            self.reports_dir,
            self.labels_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def discover_readonly_news_files(self) -> Dict[str, Path]:
        """Return existing read-only news datasets discovered in the workspace."""
        candidates: Dict[str, Path] = {
            "master_news_corpus_complete": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "master_news_corpus_complete.csv",
            "psx_sector_and_stock_news_complete": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "psx_sector_and_stock_news_complete.csv",
            "news_articles_clean": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "news_articles_clean.csv",
            "financial_news": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "financial_news.csv",
            "financial_news_historical_2002_2026": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "financial_news_historical_2002_2026.csv",
            "news_entities_clean": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "news_entities_clean.csv",
            "live_news_cache": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "live_news_cache.json",
            "master_combined_raw": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "master_combined_raw.jsonl",
        }
        # Fallback to workspace `news data/` if psx all data path is absent
        fallback_corpus = self.news_data_dir / "processed" / "master_news_corpus_complete.csv"
        if not candidates["master_news_corpus_complete"].exists() and fallback_corpus.exists():
            candidates["master_news_corpus_complete"] = fallback_corpus

        return {k: v for k, v in candidates.items() if v.exists()}

    def discover_readonly_company_files(self) -> Dict[str, Path]:
        """Return existing read-only PSX company & ticker metadata files."""
        candidates: Dict[str, Path] = {
            "companies_clean": self.psx_all_data_dir
            / "8_companies_metadata"
            / "companies_clean.csv",
            "psx_companies_directory": self.psx_all_data_dir
            / "8_companies_metadata"
            / "psx_companies_directory.csv",
            "kse100_constituents": self.psx_all_data_dir
            / "8_companies_metadata"
            / "kse100_constituents.csv",
            "stock_sectors": self.psx_all_data_dir
            / "7_news_and_sentiment"
            / "stock_sectors.json",
            "sarmaya_company_profiles_dir": self.psx_all_data_dir
            / "3_fundamentals_and_financials"
            / "sarmaya_company_profiles",
        }
        # Fallback inside InvestOPak backend
        if not candidates["stock_sectors"].exists():
            fb = self.investopak_dir / "backend" / "data" / "stock_sectors.json"
            if fb.exists():
                candidates["stock_sectors"] = fb
        return {k: v for k, v in candidates.items() if v.exists()}

    def read_postgres_url(self) -> Optional[str]:
        """Read DATABASE_URL from .env or environment without modifying anything."""
        env_val = os.environ.get("DATABASE_URL")
        if env_val:
            return env_val.replace("postgresql+psycopg2://", "postgresql://")
        if self.env_file_path.exists():
            try:
                for line in self.env_file_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    stripped = line.strip()
                    if stripped.startswith("DATABASE_URL="):
                        val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                        if val:
                            return val.replace("postgresql+psycopg2://", "postgresql://")
            except OSError:
                return None
        return None


_DEFAULT_SETTINGS: Optional[Module2Settings] = None


def get_settings() -> Module2Settings:
    global _DEFAULT_SETTINGS
    if _DEFAULT_SETTINGS is None:
        _DEFAULT_SETTINGS = Module2Settings()
        _DEFAULT_SETTINGS.ensure_artifact_dirs()
    return _DEFAULT_SETTINGS
