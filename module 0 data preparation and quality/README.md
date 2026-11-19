# InvestOPak (PSXpert) — Module 0: Complete Data Cleaning, Validation & Feature Preparation

A standalone, strictly isolated, non-destructive, versioned, and point-in-time-safe **Data Preparation & Quality Assurance Module** for the Pakistan Stock Exchange (PSX).

## Non-Destructive Flow & Strict Isolation

```text
Original Data (Read-Only) → Audit & SHA-256 Manifest → Cleaning & Validation → Versioned Parquet (v1.0.0) + Quarantines → Quality Scorecards & Reports
```

- **Zero** original datasets, databases, Module 1 files, Module 2 files, HMM/GA modules, or main InvestOPak backend files are modified or overwritten.
- **Zero** ML models are trained and **zero** new sentiment predictions are generated in Module 0.
- Original file SHA-256 hashes are captured before execution and verified unchanged after execution.
- Immutable versioning prevents silent overwriting of existing dataset versions.

---

## Reproducible Commands

### 1. Run Complete Module 0 Pipeline

```powershell
python "PSX-prototype-\module 0 data preparation and quality\run_pipeline.py" --version v1.0.0
```

To create a new immutable version without overwriting `v1.0.0`:

```powershell
python "PSX-prototype-\module 0 data preparation and quality\run_pipeline.py" --version v1.0.1
```

### 2. Run Automated Test Suite (Synthetic Fixtures Only)

```powershell
python -m pytest "PSX-prototype-\module 0 data preparation and quality\tests" -v
```

### 3. Loading Cleaned Versioned Outputs in Downstream Modules

```python
import sys
from pathlib import Path

sys.path.insert(0, r"PSX-prototype-\module 0 data preparation and quality")
from alignment.combined_feature_view import PointInTimeFeatureStore

store = PointInTimeFeatureStore(version="v1.0.0")
market_df = store.load_cleaned_market()
pit_fundamentals = store.load_cleaned_fundamentals(pit_eligible_only=True)
canonical_news = store.load_cleaned_news(canonical_only=True)
aligned_ogdc = store.load_aligned_feature_view(ticker="OGDC", as_of="2026-10-15T15:30:00+05:00")
```

---

## Key Outputs (Inside `artifacts/`)

- `artifacts/reports/complete_data_inventory.md` & `artifacts/metrics/complete_data_inventory.json`
- `artifacts/reports/before_and_after_comparison.md` & `artifacts/metrics/module0_quality_summary.json`
- `artifacts/raw_manifests/source_manifest_v1.0.0.json`
- `artifacts/cleaned/v1.0.0/`:
  - `company_registry_canonical.parquet` & `ticker_mapping_table.parquet`
  - `market_indices_kse100_cleaned.parquet` & `market_ohlcv_kse100_cleaned.parquet`
  - `fundamentals_statements_cleaned.parquet` & `fundamentals_ratios_cleaned.parquet`
  - `news_cleaned.parquet` & `news_duplicate_mapping.parquet`
- `artifacts/quarantined/v1.0.0/`:
  - `market_ohlcv_quarantined.parquet`, `market_ohlcv_conflicts.parquet`, `market_anomalies_classified.parquet`
  - `fundamentals_quarantined.parquet`, `fundamental_anomalies_classified.parquet`
  - `news_quarantined.parquet`, `news_anomalies_classified.parquet`
- `artifacts/features/v1.0.0/`:
  - `technical_features_cleaned.parquet`
  - `fundamental_features_pit_only.parquet`
  - `news_metadata_features_market.parquet` & `news_metadata_features_company.parquet`
  - `aligned_pit_feature_view.parquet`
