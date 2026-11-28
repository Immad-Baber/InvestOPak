# InvestOPak — Purged_v2 Feature Schema Discrepancy Report

## 1. Exact Feature Count Comparison
- **Original Frozen Checkpoints**: `5D TN = 63` (52 tech + 11 news), `10D TNH Proxy = 66` (52 tech + 11 news + 3 proxy), `20D TFN = 75` (52 tech + 12 fundamental + 11 news).
- **Purged_v2 Checkpoints**: `5D = 104`, `10D = 107`, `20D = 104`.

## 2. Root Causes
1. **Uncontrolled Feature Expansion**: `train_purged_corrected_candidates.py` selected all non-OHLCV columns from `track_a_technical_panel.parquet` and all `news_*` columns from `track_c_news_panel.parquet` instead of using the exact original allowlists (`63 / 66 / 75`).
2. **Accidental Exclusion of 20D Fundamentals**: `purged_v2` `20D` did not merge `unified_fundamentals_v2.parquet`, omitting the 12 point-in-time fundamental features (hence `104` features instead of `75`).

## 3. Resolution (`purged_v3`)
`purged_v3` (`investopak_fusion_research/models/purged_v3/`) restores the **exact** ordered feature allowlists (`63 / 66 / 75`) extracted from the original `.joblib` checkpoints (see `EXACT_ORIGINAL_FEATURE_SCHEMA.csv`).
