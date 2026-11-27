"""Strictly read-only connector reading cleaned Module 0 v1.0.1 outputs into Module 2.

NEVER modifies any file inside `module 0 data preparation and quality/`.
Preserves Module 0 canonical `article_id`, `source`, `publication_timestamp`,
`syndication_cluster_id`, `is_canonical_in_cluster`, `text_coverage`, and
duplicate-story mappings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import Module2Settings, get_settings
from preprocessing.cleaning import CleanedArticle

REQUIRED_NEWS_COLUMNS = {
    "article_id",
    "dataset_origin",
    "source",
    "original_url",
    "canonical_url",
    "publication_timestamp",
    "publication_date",
    "timestamp_precision",
    "original_headline",
    "clean_headline",
    "clean_summary",
    "clean_body",
    "text_coverage",
    "char_length",
    "word_count",
    "language",
    "syndication_cluster_id",
    "is_canonical_in_cluster",
    "is_pit_eligible",
}


class Module0ReadOnlyConnector:
    """Read-only adapter loading Module 0 immutable versioned datasets (default: v1.0.1)."""

    def __init__(
        self,
        module0_version: str = "v1.0.1",
        settings: Optional[Module2Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.module0_version = module0_version
        self.module0_root = self.settings.repo_root / "module 0 data preparation and quality"
        self.cleaned_dir = self.module0_root / "artifacts" / "cleaned" / module0_version
        self.features_dir = self.module0_root / "artifacts" / "features" / module0_version

    @property
    def news_cleaned_path(self) -> Path:
        return self.cleaned_dir / "news_cleaned.parquet"

    @property
    def news_duplicate_mapping_path(self) -> Path:
        return self.cleaned_dir / "news_duplicate_mapping.parquet"

    @property
    def company_registry_path(self) -> Path:
        return self.cleaned_dir / "company_registry_canonical.parquet"

    @property
    def ticker_mapping_path(self) -> Path:
        return self.cleaned_dir / "ticker_mapping_table.parquet"

    @property
    def news_metadata_company_path(self) -> Path:
        return self.features_dir / "news_metadata_features_company.parquet"

    def verify_paths_and_schemas(self) -> Dict[str, Any]:
        """Verify all expected Module 0 v1.0.1 read-only files and required schema columns exist."""
        checks: Dict[str, Any] = {
            "module0_version": self.module0_version,
            "module0_root": str(self.module0_root),
            "files": {},
            "all_valid": True,
        }
        targets = {
            "news_cleaned": (self.news_cleaned_path, REQUIRED_NEWS_COLUMNS),
            "news_duplicate_mapping": (self.news_duplicate_mapping_path, {"duplicate_article_id", "canonical_article_id", "syndication_cluster_id"}),
            "company_registry_canonical": (self.company_registry_path, {"canonical_company_id", "canonical_ticker", "company_name", "sector_canonical"}),
            "ticker_mapping_table": (self.ticker_mapping_path, {"original_ticker", "canonical_ticker", "change_type"}),
            "news_metadata_features_company": (self.news_metadata_company_path, {"canonical_ticker", "trading_date", "available_from_timestamp"}),
        }
        for name, (path, req_cols) in targets.items():
            if not path.exists():
                checks["files"][name] = {"exists": False, "path": str(path), "missing_columns": sorted(req_cols)}
                checks["all_valid"] = False
                continue
            df = pd.read_parquet(path)
            cols = set(df.columns)
            missing = sorted(req_cols - cols)
            checks["files"][name] = {
                "exists": True,
                "path": str(path),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "missing_columns": missing,
            }
            if missing:
                checks["all_valid"] = False
        return checks

    def load_cleaned_news_df(self, canonical_only: bool = True, pit_eligible_only: bool = True) -> pd.DataFrame:
        if not self.news_cleaned_path.exists():
            raise FileNotFoundError(f"Module 0 cleaned news not found: {self.news_cleaned_path}")
        df = pd.read_parquet(self.news_cleaned_path)
        missing = REQUIRED_NEWS_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Module 0 news_cleaned.parquet missing required columns: {sorted(missing)}")
        if canonical_only:
            df = df[df["is_canonical_in_cluster"] == True]
        if pit_eligible_only:
            df = df[df["is_pit_eligible"] == True]
        return df.reset_index(drop=True)

    def load_cleaned_articles(
        self,
        canonical_only: bool = True,
        pit_eligible_only: bool = True,
    ) -> List[CleanedArticle]:
        """Convert Module 0 v1.0.1 news_cleaned.parquet into Module 2 CleanedArticle records."""
        df = self.load_cleaned_news_df(canonical_only=canonical_only, pit_eligible_only=pit_eligible_only)
        articles: List[CleanedArticle] = []
        for r in df.to_dict(orient="records"):
            clean_hl = str(r.get("clean_headline") or "").strip()
            clean_sum = str(r.get("clean_summary") or "").strip()
            clean_body = str(r.get("clean_body") or "").strip()
            cov = str(r.get("text_coverage") or "HEADLINE_ONLY")

            if cov == "FULL_TEXT" and clean_body:
                parts = [clean_hl]
                if clean_sum and clean_sum.lower() not in clean_body.lower()[:300]:
                    parts.append(clean_sum)
                parts.append(clean_body)
                analysis_text = ". ".join(p for p in parts if p).strip()
            elif cov == "HEADLINE_AND_SUMMARY" and clean_sum:
                analysis_text = f"{clean_hl}. {clean_sum}".strip(". ").strip()
            else:
                analysis_text = clean_hl

            raw_t = str(r.get("raw_tickers_metadata") or "").strip()
            existing_tickers = [t.strip().upper() for t in raw_t.split(",") if t.strip()] if raw_t else []

            pub_ts = r.get("publication_timestamp")
            pub_ts_str = str(pub_ts) if pub_ts is not None and not pd.isna(pub_ts) else None
            pub_dt = r.get("publication_date")
            pub_dt_str = str(pub_dt) if pub_dt is not None and not pd.isna(pub_dt) else None

            dup_type = str(r.get("duplicate_type") or "CANONICAL_UNIQUE")
            articles.append(
                CleanedArticle(
                    article_id=str(r["article_id"]),
                    dataset_origin=str(r.get("dataset_origin") or f"module0_{self.module0_version}"),
                    source=str(r.get("source") or "Unknown"),
                    original_url=str(r.get("original_url") or ""),
                    canonical_url=str(r.get("canonical_url") or ""),
                    raw_published_at=str(r.get("raw_published_at") or "") or None,
                    publication_timestamp=pub_ts_str,
                    publication_date=pub_dt_str,
                    timestamp_precision=str(r.get("timestamp_precision") or "DATE_ONLY"),
                    original_headline=str(r.get("original_headline") or clean_hl),
                    original_summary=clean_sum,
                    original_body=clean_body,
                    clean_headline=clean_hl,
                    clean_summary=clean_sum,
                    clean_body=clean_body,
                    analysis_text=analysis_text,
                    text_coverage=cov,
                    char_length=int(r.get("char_length") or len(analysis_text)),
                    word_count=int(r.get("word_count") or len(analysis_text.split())),
                    language=str(r.get("language") or "en"),
                    language_confidence=0.95 if str(r.get("language") or "en") == "en" else 0.5,
                    is_valid=True,
                    invalid_reason=None,
                    is_exact_duplicate=(dup_type in ("EXACT_URL_DUPLICATE", "EXACT_HEADLINE_DUPLICATE")),
                    is_near_duplicate=(dup_type == "NEAR_DUPLICATE_SYNDICATED"),
                    syndication_cluster_id=str(r.get("syndication_cluster_id") or r["article_id"]),
                    is_canonical_in_cluster=bool(r.get("is_canonical_in_cluster", True)),
                    existing_tickers=existing_tickers,
                    existing_unverified_sentiment=str(r.get("existing_unverified_sentiment") or "") or None,
                )
            )
        return articles

    def load_duplicate_mapping_df(self) -> pd.DataFrame:
        return pd.read_parquet(self.news_duplicate_mapping_path) if self.news_duplicate_mapping_path.exists() else pd.DataFrame()

    def load_company_registry_df(self) -> pd.DataFrame:
        return pd.read_parquet(self.company_registry_path) if self.company_registry_path.exists() else pd.DataFrame()

    def load_ticker_mapping_df(self) -> pd.DataFrame:
        return pd.read_parquet(self.ticker_mapping_path) if self.ticker_mapping_path.exists() else pd.DataFrame()
