# InvestOPak — Controlled HMM vs. Momentum Proxy Comparison Results (FYP1 Final)

**Horizon & Task:** 10-Trading-Day 3-Class Return (`Bullish > +2.5%`, `Neutral [-2.5%, +2.5%]`, `Bearish < -2.5%`)  
**Splits (Strictly Purged):**
- **Train (`<= 2023`, 10D boundary purged)**: `117,084` samples
- **Out-of-Sample Calibration (`2024`, 10D boundary purged)**: `23,427` samples
- **Holdout Test (`2025–2026`)**: `41,206` samples (Majority Baseline Accuracy: `35.94%`)

---

## 1. Controlled Experiment Matrix (Causal HMM Only)
All HMM experiments (`C` and `D`) used **strictly causal forward filtering** (`P(S_t | x_{1:t})`) with HMM parameters fitted exclusively on years `< Y` (no future observations or full-sequence smoothing).

| Experiment | Features | Acc | 95% Date-Block CI | Bal Acc | Macro F1 | Log Loss | Brier | ECE |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **A: Tech + News** | 63 | 0.4238 | [0.4083, 0.4398] | 0.4245 | 0.4227 | 1.0772 | 0.6521 | 0.0400 |
| **B: Tech + News + Momentum Proxy** | 66 | 0.4203 | [0.4051, 0.4372] | 0.4216 | 0.4180 | 1.0762 | 0.6520 | 0.0436 |
| **C: Tech + News + Causal HMM Hard** | 66 | **0.4273** | [0.4120, 0.4437] | **0.4287** | **0.4259** | 1.0736 | 0.6496 | 0.0350 |
| **D: Tech + News + Causal HMM Probs** | 66 | 0.4232 | [0.4082, 0.4380] | 0.4225 | 0.4224 | **1.0724** | **0.6494** | **0.0341** |

---

## 2. Regime-Stratified Accuracy & Per-Class Metrics
- **Experiment C (Causal HMM Hard States)**:
  - Per-Class Precision (`Bear / Sideways / Bull`): `0.4304 / 0.4738 / 0.3939`
  - Per-Class Recall (`Bear / Sideways / Bull`): `0.3903 / 0.3790 / 0.5168`
  - Accuracy by Market Regime (`Bear n=10,215 / Sideways n=22,755 / Bull n=8,236`): `0.4662 / 0.4296 / 0.3730`
- **Experiment D (Causal HMM Filtered Probabilities)**:
  - Achieved the **lowest Log Loss (`1.0724`)**, **lowest Brier (`0.6494`)**, **lowest ECE (`0.0341`)**, and highest Bull-regime accuracy (`0.3859` vs `0.3635` for Momentum Proxy).

---

## 3. Conclusion & Integration Recommendation
1. **Causal Gaussian HMM outperforms the 20D Momentum Proxy** across accuracy (`+0.70%`), balanced accuracy (`+0.71%`), Macro F1 (`+0.79%`), log loss (`-0.0026` to `-0.0038`), and calibration error (`-0.0086` to `-0.0095`).
2. **FYP1 Final Production Freeze**: Existing `candidate_10d_tnh.joblib` remains **unmodified** for FYP1 Final parity and is accurately documented as using the 20D momentum proxy.
3. **FYP2 Retraining Recommendation**: Replace the momentum proxy features in future 10D model retraining with causal Gaussian HMM filtered probabilities / hard states.
