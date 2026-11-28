# InvestOPak — Final Temporal Leakage & Calibration Correction (FYP1 Final)

**Script:** `scratch/train_purged_corrected_candidates.py`  
**Output Checkpoints:** `investopak_fusion_research/models/purged_v2/` (original production checkpoints in `InvestOPak/backend/models/` preserved untouched).

---

## 1. Point-in-Time Feature Audit
- Audited all `104` (`5D`/`20D`) and `107` (`10D`) feature columns from `track_a_technical_panel.parquet`, `track_c_news_panel.parquet` (`news_*`), and KSE-100 momentum proxy.
- **Result**: `leaked_feature_columns = []` (`leakage_check_passed = true`). Zero `fwd_*`, `target_*`, or future-price columns enter `X`.

## 2. Strictly Purged Chronological Splits
- **Train (`<= 2023-12-31`, last `H` trading days of 2023 purged)**: `161,848` (5D), `161,343` (10D), `160,333` (20D). Every training label realization precedes `2024-01-01`.
- **OOS Calibration (`2024`, last `H` trading days of 2024 purged)**: `24,199` (5D), `23,694` (10D), `22,684` (20D). Every calibration label realization precedes `2025-01-01`.
- **Retrospective Post-Selection Evaluation (`2025-01-01 .. 2026-10-01`)**: `41,447` (5D), `41,417` (10D), `41,357` (20D). Explicitly classified as **retrospective post-selection evaluation** (not an untouched test set).

## 3. Uncalibrated vs. OOS-Calibrated Results
- **5D (`T_oos = 1.8185`)**: Acc `0.4181`, BalAcc `0.4039`, MacroF1 `0.3850`, LogLoss `1.0857 -> 1.0741`, Brier (multiclass sum) `0.6572 -> 0.6501`, ECE `0.0554 -> 0.0075`.
- **10D (`T_oos = 10.0000`)**: Acc `0.3393`, BalAcc `0.3525`, MacroF1 `0.2347`, LogLoss `1.3045 -> 1.0952`, Brier (multiclass sum) `0.8028 -> 0.6644`, ECE `0.2900 -> 0.0250`.
- **20D (`T_oos = 10.0000`)**: Acc `0.5132`, BalAcc `0.5166`, MacroF1 `0.4459`, LogLoss `0.9296 -> 0.6949`, Brier (**single-positive-class** `mean((p_1 - y)^2)`) `0.3357 -> 0.2509`, ECE `0.2653 -> 0.0202`.
