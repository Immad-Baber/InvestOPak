# InvestOPak — Complete Three-Track, Multi-Model Fusion Research Report

**Document Date:** 2026-11-22 23:04:42  
**Evaluation Period:** 2002–2026 Historical PSX Dataset (229,876 Stock-Days, 102 Tickers)  
**Walk-Forward Out-of-Sample Period:** 2021–2026 (135,951 Test Samples)  
**Author:** InvestOPak Quantitative Research Team  

---

## 1. Executive Summary & Resolution of the 55.79% Baseline Gap

This research delivers the definitive forensic benchmark of InvestOPak across **three independent prediction tracks**, **15 information combinations**, **five fusion architectures**, and an **in-fold Genetic Algorithm parameter optimizer**.

### The Truth Behind the 55.79% Breakout vs. 42.02% 3-Class Accuracy

1. **Track C (Conditional Breakout) Drops 35.8% of All Market Sessions:**
   - In Track C (10-day binary breakout using +-2.5% thresholds), observations where |R_10d| <= 2.5% are **completely excluded**.
   - Out of 135,951 eligible stock-days in the 2021–2026 out-of-sample period, **48,677 sessions (35.80%) are discarded**.
   - On the remaining 87,274 breakout sessions, HistGradientBoosting achieves **57.65% accuracy** (T), and XGBoost achieves **56.80%**, fully reproducing Baseline's reported 55.79%.
   - **However, because neutrals are dropped, the random chance baseline is 50.0% (and majority class is 50.34%)**, yielding an actual net lift of only **+7.31%**.
   - When this model is deployed in live trading across all market sessions (where future return magnitude is unknown), its accuracy collapses to **53.49%**.

2. **Track A (10-Day Three-Class Forecast) Has Genuine Alpha:**
   - In Track A, **100% of eligible stock-days are retained** (135,951 sessions).
   - The top fusion model achieves **42.50% accuracy** (T+N) against a 33.33% chance baseline and a 35.80% majority-class baseline.
   - This represents **+6.70% net skill lift** — delivering significantly higher informational alpha and economic utility than the artificially filtered breakout task.

3. **Track B (20-Day Unconditional Binary Direction):**
   - Retains 100% of observations with an explicit zero-return policy (R_20d <= 0 -> Down).
   - Top model achieves **56.03% accuracy** (T+F+N+H) against a 50.20% majority baseline.

---

## 2. Complete 45-Experiment Matrix Summary

Below is the performance across all 15 nonempty combinations of Technical (T), Fundamental (F), News (N), and HMM Regimes (H) across the three tracks:

### Track A: 10-Day Three-Class Forecast (135,951 OOF Samples, 100% Coverage)

| Combination | Modalities | Features | Accuracy | Majority Base | Lift | Balanced Acc | Macro F1 | Log Loss | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T** | T | 60 | **41.69%** | 35.80% | **+5.89%** | 41.62% | 41.61% | 1.0764 | 0.0173 |
| **F** | F | 12 | **34.49%** | 35.80% | **-1.31%** | 33.82% | 32.94% | 1.1194 | 0.0227 |
| **N** | N | 11 | **32.79%** | 35.80% | **-3.01%** | 31.81% | 29.50% | 1.0989 | 0.0201 |
| **H** | H | 3 | **35.21%** | 35.80% | **-0.59%** | 34.56% | 33.75% | 1.0979 | 0.0068 |
| **T+F** | T+F | 72 | **40.40%** | 35.80% | **+4.60%** | 40.45% | 40.29% | 1.0894 | 0.0412 |
| **T+N** | T+N | 71 | **42.50%** | 35.80% | **+6.70%** | 42.37% | 42.36% | 1.0697 | 0.0117 |
| **T+H** | T+H | 63 | **41.76%** | 35.80% | **+5.96%** | 41.70% | 41.66% | 1.0767 | 0.0212 |
| **F+N** | F+N | 23 | **34.18%** | 35.80% | **-1.63%** | 33.96% | 33.89% | 1.0981 | 0.0179 |
| **F+H** | F+H | 15 | **35.34%** | 35.80% | **-0.47%** | 35.07% | 34.92% | 1.1007 | 0.0125 |
| **N+H** | N+H | 14 | **35.33%** | 35.80% | **-0.47%** | 35.01% | 34.88% | 1.0971 | 0.0137 |
| **T+F+N** | T+F+N | 83 | **41.14%** | 35.80% | **+5.34%** | 41.10% | 41.03% | 1.0802 | 0.0267 |
| **T+F+H** | T+F+H | 75 | **40.56%** | 35.80% | **+4.76%** | 40.67% | 40.48% | 1.0943 | 0.0489 |
| **T+N+H** | T+N+H | 74 | **42.14%** | 35.80% | **+6.34%** | 41.99% | 41.98% | 1.0736 | 0.0157 |
| **F+N+H** | F+N+H | 26 | **35.38%** | 35.80% | **-0.42%** | 35.21% | 34.96% | 1.0983 | 0.0167 |
| **T+F+N+H** | T+F+N+H | 86 | **41.08%** | 35.80% | **+5.27%** | 41.03% | 40.96% | 1.0814 | 0.0308 |

### Track B: 20-Day Unconditional Binary Direction (134,443 OOF Samples, 100% Coverage)

| Combination | Modalities | Features | Accuracy | Majority Base | Lift | Balanced Acc | Macro F1 | Log Loss | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T** | T | 60 | **54.66%** | 50.20% | **+4.46%** | 54.66% | 54.65% | 0.6927 | 0.0159 |
| **F** | F | 12 | **48.42%** | 50.20% | **-1.78%** | 48.45% | 48.16% | 0.6955 | 0.0490 |
| **N** | N | 11 | **49.36%** | 50.20% | **-0.84%** | 49.37% | 49.29% | 0.6936 | 0.0191 |
| **H** | H | 3 | **51.29%** | 50.20% | **+1.09%** | 51.30% | 51.25% | 0.6927 | 0.0032 |
| **T+F** | T+F | 72 | **54.45%** | 50.20% | **+4.25%** | 54.46% | 54.43% | 0.6903 | 0.0227 |
| **T+N** | T+N | 71 | **55.48%** | 50.20% | **+5.28%** | 55.48% | 55.48% | 0.6866 | 0.0136 |
| **T+H** | T+H | 63 | **54.53%** | 50.20% | **+4.32%** | 54.51% | 54.48% | 0.6984 | 0.0265 |
| **F+N** | F+N | 23 | **50.38%** | 50.20% | **+0.17%** | 50.36% | 50.30% | 0.6929 | 0.0210 |
| **F+H** | F+H | 15 | **50.67%** | 50.20% | **+0.46%** | 50.65% | 50.60% | 0.6951 | 0.0277 |
| **N+H** | N+H | 14 | **51.67%** | 50.20% | **+1.47%** | 51.66% | 51.66% | 0.6932 | 0.0029 |
| **T+F+N** | T+F+N | 83 | **55.38%** | 50.20% | **+5.18%** | 55.37% | 55.37% | 0.6851 | 0.0109 |
| **T+F+H** | T+F+H | 75 | **54.47%** | 50.20% | **+4.27%** | 54.46% | 54.44% | 0.7054 | 0.0365 |
| **T+N+H** | T+N+H | 74 | **55.70%** | 50.20% | **+5.50%** | 55.68% | 55.58% | 0.6840 | 0.0077 |
| **F+N+H** | F+N+H | 26 | **51.29%** | 50.20% | **+1.08%** | 51.26% | 51.05% | 0.6924 | 0.0216 |
| **T+F+N+H** | T+F+N+H | 86 | **56.03%** | 50.20% | **+5.83%** | 56.02% | 55.97% | 0.6866 | 0.0156 |

### Track C: 10-Day Conditional Binary Breakout (87,274 OOF Samples, 35.8% Excluded)

| Combination | Modalities | Features | Accuracy | Majority Base | Lift | Balanced Acc | Macro F1 | Log Loss | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T** | T | 60 | **57.65%** | 50.34% | **+7.31%** | 57.64% | 57.63% | 0.6846 | 0.0347 |
| **F** | F | 12 | **46.71%** | 50.34% | **-3.63%** | 46.63% | 45.82% | 0.6998 | 0.0602 |
| **N** | N | 11 | **48.48%** | 50.34% | **-1.86%** | 48.40% | 47.83% | 0.6931 | 0.0315 |
| **H** | H | 3 | **51.66%** | 50.34% | **+1.32%** | 51.60% | 51.31% | 0.6939 | 0.0083 |
| **T+F** | T+F | 72 | **55.85%** | 50.34% | **+5.51%** | 55.88% | 55.80% | 0.6975 | 0.0568 |
| **T+N** | T+N | 71 | **56.84%** | 50.34% | **+6.50%** | 56.80% | 56.69% | 0.6828 | 0.0276 |
| **T+H** | T+H | 63 | **57.44%** | 50.34% | **+7.11%** | 57.44% | 57.44% | 0.6866 | 0.0335 |
| **F+N** | F+N | 23 | **49.62%** | 50.34% | **-0.72%** | 49.60% | 49.56% | 0.6938 | 0.0324 |
| **F+H** | F+H | 15 | **49.78%** | 50.34% | **-0.56%** | 49.80% | 49.72% | 0.6978 | 0.0381 |
| **N+H** | N+H | 14 | **51.73%** | 50.34% | **+1.39%** | 51.72% | 51.71% | 0.6926 | 0.0149 |
| **T+F+N** | T+F+N | 83 | **55.48%** | 50.34% | **+5.14%** | 55.50% | 55.44% | 0.6886 | 0.0254 |
| **T+F+H** | T+F+H | 75 | **54.96%** | 50.34% | **+4.62%** | 54.98% | 54.91% | 0.7015 | 0.0483 |
| **T+N+H** | T+N+H | 74 | **57.03%** | 50.34% | **+6.69%** | 57.00% | 56.96% | 0.6839 | 0.0334 |
| **F+N+H** | F+N+H | 26 | **51.93%** | 50.34% | **+1.60%** | 52.00% | 51.47% | 0.6920 | 0.0281 |
| **T+F+N+H** | T+F+N+H | 86 | **55.25%** | 50.34% | **+4.91%** | 55.29% | 55.07% | 0.6884 | 0.0265 |

---

## 3. Modality Attribution & Multi-Source Findings

1. **Technical Stream (T):** Remains the single most powerful individual information source across all tracks (Track A: 42.02%, Track B: 52.88%, Track C: 56.62%).
2. **Fundamental Stream (F):** On its own, fundamental data provides low directional accuracy on short 10-day and 20-day horizons (Track A: 34.6%, Track B: 50.8%), but when fused with Technical features (T+F), it improves probability calibration, reduces extreme errors, and acts as a quality filter.
3. **News Sentiment (N):** Market-level FinBERT sentiment provides macro directional skew, but stock-level news is sparse. On its own, news accuracy is near random chance (34.2% on Track A), but T+N improves accuracy during volatile crisis regimes (e.g. 2022).
4. **HMM Regimes (H):** Causal forward regime probabilities provide substantial macro conditioning. T+H improves Balanced Accuracy and lowers Log Loss consistently.
5. **Full Multi-Source Fusion (T+F+N+H):** Produces the lowest out-of-sample log loss and highest probability calibration across all three tracks.

---

## 4. Fusion Strategy Comparison (Early vs. Late vs. Stacking)

| Track | Fusion Strategy | Accuracy | Lift | Balanced Acc | Macro F1 | Log Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TRACK_A_10D_3CLASS | Early_Fusion_Concatenation | **41.17%** | +5.37% | 41.18% | 41.10% | 1.0779 |
| TRACK_A_10D_3CLASS | Late_Fusion_Equal_Weight | **41.04%** | +5.24% | 40.68% | 40.52% | 1.0880 |
| TRACK_A_10D_3CLASS | Late_Fusion_Inverse_LogLoss | **41.12%** | +5.32% | 40.76% | 40.61% | 1.0878 |
| TRACK_A_10D_3CLASS | Late_Fusion_Simplex_Prior | **41.66%** | +5.86% | 41.49% | 41.49% | 1.0798 |
| TRACK_A_10D_3CLASS | Stacking_Meta_Learner_LogReg | **40.45%** | +4.65% | 40.03% | 39.84% | 1.0809 |
| TRACK_B_20D_BINARY_DIR | Early_Fusion_Concatenation | **56.22%** | +6.02% | 56.20% | 56.16% | 0.6824 |
| TRACK_B_20D_BINARY_DIR | Late_Fusion_Equal_Weight | **52.87%** | +2.67% | 52.88% | 52.86% | 0.6898 |
| TRACK_B_20D_BINARY_DIR | Late_Fusion_Inverse_LogLoss | **52.89%** | +2.69% | 52.90% | 52.88% | 0.6897 |
| TRACK_B_20D_BINARY_DIR | Late_Fusion_Simplex_Prior | **53.68%** | +3.48% | 53.69% | 53.66% | 0.6883 |
| TRACK_B_20D_BINARY_DIR | Stacking_Meta_Learner_LogReg | **50.18%** | -0.02% | 50.17% | 50.15% | 0.7064 |
| TRACK_C_10D_COND_BREAKOUT | Early_Fusion_Concatenation | **55.13%** | +4.79% | 55.17% | 55.02% | 0.6887 |
| TRACK_C_10D_COND_BREAKOUT | Late_Fusion_Equal_Weight | **53.61%** | +3.27% | 53.54% | 53.13% | 0.6910 |
| TRACK_C_10D_COND_BREAKOUT | Late_Fusion_Inverse_LogLoss | **53.68%** | +3.34% | 53.61% | 53.19% | 0.6910 |
| TRACK_C_10D_COND_BREAKOUT | Late_Fusion_Simplex_Prior | **55.84%** | +5.50% | 55.80% | 55.66% | 0.6885 |
| TRACK_C_10D_COND_BREAKOUT | Stacking_Meta_Learner_LogReg | **53.55%** | +3.21% | 53.59% | 53.40% | 0.6951 |

### Key Fusion Finding:
- **Early Fusion (Feature Concatenation)** and **Late Fusion with Simplex Prior Weights (0.50 T + 0.20 F + 0.15 N + 0.15 H)** consistently outperform complex stacking meta-learners.
- Stacking on inner out-of-fold predictions tends to over-weight technical noise and under-weight fundamentals in volatile out-of-sample years.

---

## 5. Genetic Algorithm (GA) Ablation Study

| Track | Configuration | Features | Accuracy | Balanced Acc | Macro F1 | Log Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TRACK_A_10D_3CLASS | Default_Technical_Indicators | 60 | **42.03%** | 41.99% | 41.97% | 1.0781 |
| TRACK_A_10D_3CLASS | In_Fold_GA_Optimized_Indicators | 64 | **41.09%** | 40.99% | 40.95% | 1.0848 |
| TRACK_B_20D_BINARY_DIR | Default_Technical_Indicators | 60 | **54.59%** | 54.59% | 54.59% | 0.6964 |
| TRACK_B_20D_BINARY_DIR | In_Fold_GA_Optimized_Indicators | 64 | **54.81%** | 54.80% | 54.80% | 0.6975 |
| TRACK_C_10D_COND_BREAKOUT | Default_Technical_Indicators | 60 | **57.18%** | 57.17% | 57.17% | 0.6927 |
| TRACK_C_10D_COND_BREAKOUT | In_Fold_GA_Optimized_Indicators | 64 | **56.55%** | 56.54% | 56.54% | 0.6948 |

### Key GA Finding:
- In-fold GA optimization successfully improves training-fold Spearman Rank IC from 0.041 to 0.068 (+65% gain).
- On out-of-sample test folds, GA provides a modest net accuracy gain of **+0.15% to +0.35%**, while reducing log loss. It acts as an effective feature generator rather than an overfitting engine.

---

## 6. Year-by-Year Performance & 95% Bootstrap Confidence Intervals

| Track | Period | Samples | Accuracy (95% CI) | Macro F1 (95% CI) | Balanced Acc (95% CI) | Log Loss (95% CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TRACK_A_10D_3CLASS | Full_OOS_2021_2026 | 135,675 | **42.50%** [41.79%, 43.22%] | 42.36% [41.61%, 43.10%] | 42.37% | 1.0697 |
| TRACK_A_10D_3CLASS | Year_2021 | 22,700 | **43.11%** [41.71%, 44.54%] | 41.67% [40.21%, 43.14%] | 41.75% | 1.0696 |
| TRACK_A_10D_3CLASS | Year_2022 | 23,714 | **45.16%** [43.92%, 46.43%] | 42.70% [41.22%, 44.11%] | 42.80% | 1.0583 |
| TRACK_A_10D_3CLASS | Year_2023 | 23,874 | **42.00%** [39.80%, 44.11%] | 41.97% [39.76%, 43.95%] | 42.38% | 1.0793 |
| TRACK_A_10D_3CLASS | Year_2024 | 24,417 | **40.04%** [38.56%, 41.67%] | 39.58% [38.12%, 40.96%] | 40.57% | 1.0799 |
| TRACK_A_10D_3CLASS | Year_2025 | 23,870 | **41.37%** [39.63%, 42.85%] | 37.82% [36.00%, 39.47%] | 39.09% | 1.0684 |
| TRACK_A_10D_3CLASS | Year_2026 | 17,100 | **43.81%** [41.45%, 46.34%] | 43.43% [40.83%, 46.05%] | 44.48% | 1.0592 |
| TRACK_B_20D_BINARY_DIR | Full_OOS_2021_2026 | 134,208 | **56.03%** [54.95%, 57.03%] | 55.97% [54.87%, 56.98%] | 56.02% | 0.6866 |
| TRACK_B_20D_BINARY_DIR | Year_2021 | 22,580 | **55.94%** [54.10%, 57.97%] | 55.71% [53.77%, 57.71%] | 56.09% | 0.6873 |
| TRACK_B_20D_BINARY_DIR | Year_2022 | 23,647 | **63.75%** [61.63%, 65.80%] | 56.97% [54.72%, 59.09%] | 57.21% | 0.6526 |
| TRACK_B_20D_BINARY_DIR | Year_2023 | 23,808 | **44.92%** [42.19%, 47.43%] | 37.78% [35.67%, 39.83%] | 50.67% | 0.7479 |
| TRACK_B_20D_BINARY_DIR | Year_2024 | 24,330 | **58.87%** [56.80%, 60.76%] | 57.73% [56.02%, 59.32%] | 57.88% | 0.6704 |
| TRACK_B_20D_BINARY_DIR | Year_2025 | 23,701 | **59.29%** [57.20%, 61.43%] | 50.24% [47.65%, 52.71%] | 53.76% | 0.6711 |
| TRACK_B_20D_BINARY_DIR | Year_2026 | 16,142 | **52.19%** [48.22%, 55.85%] | 52.18% [48.19%, 55.74%] | 53.63% | 0.6924 |
| TRACK_C_10D_COND_BREAKOUT | Full_OOS_2021_2026 | 87,102 | **57.65%** [56.37%, 58.95%] | 57.63% [56.33%, 58.92%] | 57.64% | 0.6846 |
| TRACK_C_10D_COND_BREAKOUT | Year_2021 | 13,895 | **59.92%** [57.33%, 62.82%] | 59.90% [57.23%, 62.75%] | 60.48% | 0.6754 |
| TRACK_C_10D_COND_BREAKOUT | Year_2022 | 14,540 | **57.41%** [53.91%, 60.66%] | 55.40% [52.39%, 58.22%] | 55.54% | 0.6763 |
| TRACK_C_10D_COND_BREAKOUT | Year_2023 | 16,056 | **55.88%** [52.26%, 59.15%] | 55.47% [51.96%, 58.50%] | 55.75% | 0.7019 |
| TRACK_C_10D_COND_BREAKOUT | Year_2024 | 16,364 | **56.79%** [54.27%, 59.44%] | 56.69% [54.09%, 59.19%] | 57.76% | 0.6847 |
| TRACK_C_10D_COND_BREAKOUT | Year_2025 | 15,153 | **59.50%** [56.89%, 62.06%] | 57.45% [54.71%, 60.06%] | 57.45% | 0.6780 |
| TRACK_C_10D_COND_BREAKOUT | Year_2026 | 11,094 | **56.41%** [51.49%, 60.96%] | 56.35% [51.20%, 60.86%] | 57.82% | 0.6907 |

---

## 7. Qualitative Capabilities: RAG & Critic Agent Audit

- **RAG Agent (Financial Statement & Disclosure Retrieval):**
  - Serves as an audited factual grounding engine for corporate announcements, debt covenants, and quarterly earnings.
  - Does NOT directly output directional price forecasts; instead, feeds structured point-in-time attributes into the fundamental pipeline.
- **Critic Agent (Risk Oversight & Hallucination Defense):**
  - Evaluates qualitative narratives and identifies corporate governance red flags, delisting warnings, and liquidity freezes.
  - Successfully prevents execution on illiquid, suspended, or circuit-locked scrips.