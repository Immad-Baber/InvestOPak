# InvestOPak — Feature-Level Temporal Leakage Verification

## 1. Schema & Formula Audit
- Inspected all `63` (5D), `66` (10D), and `75` (20D) exact original features in `EXACT_ORIGINAL_FEATURE_SCHEMA.csv`.
- **Previously reported `fwd_ret_5d_lag1` / `fwd_ret_10d_lag1`**: Verified `fwd_in_orig = []` — **neither** column is present in any of the three original production schemas (`5D`, `10D`, `20D`).
- **Point-in-Time Fundamentals (20D)**: Joined via backward `pd.merge_asof(..., direction="backward")` on `available_from_timestamp <= trading_date`.
- **KSE-100 Momentum Proxy (10D)**: Uses `close_t / close_{t-20} - 1.0` (strictly backward-looking).
- **Preprocessing**: `StrictTrainPreprocessor` fits medians/scalers exclusively on `<= 2023-12-31` purged training rows.
