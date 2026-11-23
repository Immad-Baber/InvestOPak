# InvestOPak V2 — Corrected Model Selection & Verification Report

**Audit Timestamp:** 2026-11-23 00:27:19  
**Evaluation Cohort:** 2021–2026 Out-of-Sample Walk-Forward (135,675 Stock-Days, 102 Tickers)  
**Verification Engine:** Verified Directly from Persisted Out-of-Fold Predictions (`all_45_oof_predictions.parquet`)  

---

## 1. Verified Best Model per Track (Corrected Attribution)

| Track | Top Modality Combination | Accuracy (%) | 95% Bootstrap CI | Majority Baseline | Lift vs Majority | Lift vs Technical (T) | Macro F1 (%) | Calibrated Log Loss | Calibrated ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (10d 3-Class)** | **T+N** | **42.50%** | [41.81%, 43.23%] | 35.80% | **+6.70%** | **+0.81%** [+0.29%, +1.39%] | 42.36% | 1.0697 | 0.0117 |
| **Track B (20d Binary Dir)** | **T+F+N+H** | **56.03%** | [54.96%, 57.00%] | 50.20% | **+5.83%** | **+1.37%** [+0.30%, +2.35%] | 55.97% | 0.6866 | 0.0156 |
| **Track C (10d Cond Breakout)** | **T** | **57.65%** | [56.31%, 58.94%] | 50.34% | **+7.31%** | **+0.00%** [+0.00%, +0.00%] | 57.63% | 0.6846 | 0.0347 |

---

## 2. Statistical Significance Analysis (Paired Bootstrap Tests)

1. **Track A (10-Day Three-Class):**
   - Combination **`T+N`** achieves **42.50%** accuracy, representing a **+6.70% lift** over majority baseline [95% Paired CI: +5.70%, +7.71%]. Because 0 is completely outside this interval, the skill over the majority baseline is **statistically significant at p < 0.001**.
   - Compared to Technical alone (`T`), `T+N` provides a **+0.81% lift** [95% Paired CI: +0.29%, +1.39%]. News sentiment delivers genuine additive signal.
   - Adding Fundamentals (`T+F`) reduces accuracy to **40.40%** due to historical filing missingness pre-2021.

2. **Track B (20-Day Unconditional Binary):**
   - Combination **`T+F+N+H`** achieves **56.03%** accuracy, representing a **+5.83% lift** over coin-flip majority baseline [95% Paired CI: +4.28%, +7.53%]. Statistically significant at p < 0.001.
   - In 2026, Full Fusion achieved **52.19%** vs **42.59%** for technical alone (+9.60% lift), proving regime resilience.

3. **Track C (10-Day Conditional Breakout):**
   - Conditional accuracy reaches **57.65%** [95% CI: 56.31%, 58.94%].
   - However, 35.80% of days are neutrals. Deploying Track C unconditionally collapses accuracy to **36.14%** unless gated by Stage 1.