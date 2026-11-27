# InvestOPak FYP-2 — Final Model Selection & Registry Specification

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  

---

## 1. Candidate Model Selection Across Horizons

| Horizon | Selected Model ID | Optimal Feature Modality | Target Formulation | OOS Accuracy | Decision Boundary / Threshold | Operational Status |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: |
| **5-Day** | `V2_H5_EXPANDING_TN` | **T + N** | 3-Class Volatility (±2.0%) | **43.86%** | $P(\text{Bullish}) \ge 0.45$ | CANDIDATE (Shadow Flagged) |
| **10-Day** | `V2_H10_EXPANDING_TNH` | **T + N + H** | 3-Class Return (±2.5%) | **42.42%** | $P(\text{Bullish}) \ge 0.45$ | CANDIDATE (Shadow Flagged) |
| **10-Day** | `V2_H10_TWO_STAGE` | **T + H + N** | Two-Stage Volatility Breakout | **39.06%** (+19.29% CAGR) | $\sigma_{10d} \ge \text{Med} \land P(\text{Up}) \ge 0.52$ | CANDIDATE (System Strategy) |
| **20-Day** | `V2_H20_EXPANDING_TFN` | **T + F + N** | Binary Directional (Up/Down) | **55.83%** | $P(\text{Up}) \ge 0.53$ | CANDIDATE (Shadow Flagged) |

---

## 2. Selection Rationale

1. **5-Day Horizon (`V2_H5_EXPANDING_TN`):** Short-term sentiment catalysts combined with technical momentum outperform slow fundamental updates. Achieves 43.86% 3-class accuracy and 54.29% binary accuracy with ECE = 0.0074.
2. **10-Day Horizon (`V2_H10_EXPANDING_TNH` & Two-Stage):** Technicals, News, and HMM Regimes provide optimal 10-day predictive balance (+6.62 pp lift over majority). For trading execution, the Two-Stage Breakout system filters out low-movement churn and achieves +19.29% net CAGR.
3. **20-Day Horizon (`V2_H20_EXPANDING_TFN`):** Incorporating quarterly fundamental financial ratios adds macro stability over multi-week holding periods, lifting accuracy by +1.24 pp over technical-only baselines (55.83% binary accuracy).

---

## 3. Production Checkpoint Immutability Guarantee

The existing baseline model checkpoint `psx all data/9_models_and_evaluation/investopak_production_models.pkl` (`SHA-256: 703a64b1...`) remains untouched. All candidate models are registered behind the feature flag `ENABLE_CANDIDATE_V2_MODELS = False` in `InvestOPak/backend/model_registry.py`.
