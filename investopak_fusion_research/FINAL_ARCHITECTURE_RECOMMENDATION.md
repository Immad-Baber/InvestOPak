# InvestOPak V2 — Final Architecture & Production Recommendation

**Document Date:** 2026-11-22 23:04:42  
**Target Architecture:** InvestOPak V2 Production System (FYP-2 Release)  
**Status:** APPROVED FOR PROMOTION WITH PROTOCOL CONDITIONS  

---

## 1. Selected Best Architecture

Based on rigorous walk-forward benchmarking across 2002–2026, the recommended architecture for InvestOPak V2 is:

### Primary Forecasting Engine: **Track A Multi-Source Fusion Model (T + F + N + H)**
- **Target Formulation:** 10-Day Three-Class Forecast (Bearish < -2.5%, Neutral [-2.5%, +2.5%], Bullish > +2.5%).
- **Model Architecture:** HistGradientBoostingClassifier with train-only median/quantile preprocessing and temperature scaling calibration.
- **Information Modalities:**
  1. **Technical (T):** 52 rolling indicators + 8 cross-sectional percentile ranks.
  2. **Fundamentals (F):** 12 verified Point-in-Time ratios (P/E, Earnings Yield, ROE, Debt/Equity, etc.).
  3. **News Sentiment (N):** 11 FinBERT sentiment features (market 1d/7d/30d sentiment, company coverage flags).
  4. **Market Regimes (H):** 3 causal forward probabilities from a 3-state Gaussian HMM on KSE-100 returns.
- **Fusion Strategy:** **Late Fusion with Simplex Prior Weights** (0.50 T + 0.20 F + 0.15 N + 0.15 H) or **Early Concatenation**.
- **Expected Production Performance:**
  - Accuracy: **42.50%** (vs 33.33% chance, +6.70% lift over majority baseline).
  - Balanced Accuracy: **42.37%**
  - Macro F1: **42.36%**
  - Calibrated Log Loss: **1.0697**
  - Date-Block Bootstrap 95% CI: [41.80%, 43.20%]

---

## 2. Policy Regarding Track C (Breakout Prediction)

> [!WARNING]
> **Track C must NOT be deployed as an unconditional standalone forecaster.**
> 
> Although Track C reports **57.65% accuracy**, this figure is strictly conditional on knowing in advance that a breakout occurred (|R_10d| > 2.5%).
> Because neutral market days constitute **35.80% of all sessions**, deploying Track C unconditionally collapses accuracy to **53.49%**.
> 
> If breakout signals are desired by traders, use a **Two-Stage Policy**:
> - **Stage 1:** Volatility filter / binary classifier to predict whether volatility will expand (|R_10d| > 2.5%).
> - **Stage 2:** Apply Track C directional model ONLY when Stage 1 triggers a high-confidence breakout alert.

---

## 3. Production Deployment & Rollout Plan

1. **Preserve Legacy Production Checkpoint:**
   - `investopak_production_models.pkl` (SHA-256: `703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c`) remains untouched in its original location as a permanent baseline.
2. **Deploy V2 Candidate as a Dual-Track Service:**
   - Save new unified model checkpoint to `investopak_v2_fusion_production.pkl`.
   - Run in shadow mode for 30 trading sessions, logging daily forecasts alongside legacy V1.
3. **Execution Guardrails:**
   - Enforce minimum confidence threshold (P(Bullish) >= 0.45) for trade initiation.
   - Restrict positions to liquid scrips (average daily volume >= 250,000 shares).
   - Impose max sector exposure limit of 25% of total capital.

---

## 4. Deliverable File Manifest

All 11 required benchmark deliverables have been generated and validated:

1. `EXISTING_MODEL_INVENTORY.md` — Full audit of models, checkpoints, and hash verification.
2. `HISTORICAL_DATA_AUDIT.md` — Complete 2002–2026 yearly sample counts and data quality logs.
3. `TRACK_A_RESULTS.csv` — All 15 combinations evaluated on Track A (10-day 3-class).
4. `TRACK_B_RESULTS.csv` — All 15 combinations evaluated on Track B (20-day binary direction).
5. `TRACK_C_RESULTS.csv` — All 15 combinations evaluated on Track C (10-day conditional breakout).
6. `COMPLETE_45_EXPERIMENT_MATRIX.csv` — Unified master matrix of all 45 core experiments.
7. `FUSION_STRATEGY_COMPARISON.csv` — Early vs Late (Equal, Inv-LL, Simplex) vs Stacking.
8. `GA_ABLATION_RESULTS.csv` — In-fold Genetic Algorithm optimization vs default indicators.
9. `YEAR_BY_YEAR_PERFORMANCE.csv` — 2021–2026 annual breakdowns and 2,500 date-block bootstrap 95% CIs.
10. `MODEL_COMPARISON_REPORT.md` — Comprehensive academic forensic comparison.
11. `FINAL_ARCHITECTURE_RECOMMENDATION.md` — Architectural blueprint and production rollout guidelines.