# InvestOPak — Calibration & Temporal Leakage Audit (FYP1 Final)

**Audit Date:** 2026-11-28  
**Scope:** Production forecasting checkpoints (`candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`) and training pipeline (`investopak_fusion_research/train_and_serialize_candidate_models.py`).  
**Status:** Verified with isolated chronological re-evaluation (`calibration_audit_results.json`); production checkpoints intentionally **preserved unchanged** per FYP1 Final freeze constraint.

---

## 1. Root-Cause Findings

### 1.1 In-Sample Temperature Scaling Overlap
In `investopak_fusion_research/train_and_serialize_candidate_models.py`, classifiers were trained on all samples with `year <= 2024`, and `fit_temperature(...)` was fitted on `year == 2024` predictions **produced by the same model that trained on 2024**.
- Because tree-based HistGradientBoosting classifiers achieve lower loss and sharper logits in-sample than out-of-sample, fitting temperature `T` on in-sample 2024 logits produced **overconfident** temperatures (`T < 1.0`):
  - **5D (`candidate_5d_tn.joblib`)**: `T_old = 0.6275`
  - **10D (`candidate_10d_tnh.joblib`)**: `T_old = 0.6258`
  - **20D (`candidate_20d_tfn.joblib`)**: `T_old = 0.5736`
- On the 2025–2026 holdout set, this in-sample sharpening severely degraded calibration (ECE = `0.0828` on 5D, `0.1030` on 10D, `0.1712` on 20D).

### 1.2 December 2024 Boundary Forward-Return Overlap
Because forward targets span `H` future trading days (`5D`, `10D`, `20D`), late-December 2024 rows in `year <= 2024` have forward return labels whose realization extends into January 2025:
- **5D**: `495` December 2024 rows extend into 2025
- **10D**: `990` December 2024 rows extend into 2025
- **20D**: `1,973` December 2024 rows extend into 2025

---

## 2. Controlled Out-of-Sample Calibration Comparison (2025–2026 Holdout)

To measure the exact impact without modifying production checkpoints, we trained an isolated HistGradientBoosting baseline on `year <= 2023` (with December 2023 purged at the boundary), fitted temperature scaling strictly out-of-sample on `2024` (with December 2024 purged), and evaluated on `2025–2026`:

| Horizon | Holdout N | Old In-Sample `T` | Corrected OOS `T` | Old Calibrated Log Loss | Corrected OOS Log Loss | Old Calibrated Brier | Corrected OOS Brier | Old Calibrated ECE | Corrected OOS ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5D** | 41,794 | 0.6275 | **1.0690** | 1.0795 | **1.0628** | 0.6510 | **0.6422** | 0.0828 | **0.0157** |
| **10D** | 41,206 | 0.6258 | **1.4482** | 1.1110 | **1.0679** | 0.6728 | **0.6463** | 0.1030 | **0.0097** |
| **20D** | 40,038 | 0.5736 | **0.9495** | 0.7703 | **0.7058** | 0.5609 | **0.5111** | 0.1712 | **0.0760** |

### Reliability Binning Summary (Corrected OOS)
- **5D**: `0.3–0.4` (`avg=0.3742, emp=0.3636`), `0.4–0.5` (`avg=0.4407, emp=0.4253`), `0.5–0.6` (`avg=0.5386, emp=0.5190`), `0.6–0.7` (`avg=0.6370, emp=0.6835`).
- **10D**: `0.3–0.4` (`avg=0.3749, emp=0.3800`), `0.4–0.5` (`avg=0.4355, emp=0.4482`), `0.5–0.6` (`avg=0.5305, emp=0.5444`), `0.6–0.7` (`avg=0.6294, emp=0.7337`).
- **20D**: `0.5–0.6` (`avg=0.5490, emp=0.5063`), `0.6–0.7` (`avg=0.6457, emp=0.5491`), `0.7–0.8` (`avg=0.7322, emp=0.5855`).

---

## 3. Recommendation for FYP2 / Post-Freeze Retraining
1. **Production Freeze Respected**: Existing checkpoints (`candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`) remain untouched for FYP1 Final parity.
2. **Future Retraining Protocol**: Fit base classifiers on `<= Y-2`, purge the last `H` trading days of `Y-2`, fit temperature scaling strictly out-of-sample on `Y-1` (purging the last `H` trading days of `Y-1`), and evaluate on `>= Y`.
