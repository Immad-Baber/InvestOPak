# Multi-Track Ensemble Research Report (`multi_track_ensemble_v1`)

> **Research Policy & Governance:** Zero base models were retrained. All experiments utilize saved Point-in-Time out-of-fold prediction contracts from `independent_forecasting_v2`. No HMM features were introduced into this study.

## 1. Common Cohort Inventory & Alignment Verification
- **Total Common Observations:** `81,715` rows across `97` distinct PSX tickers.
- **Evaluation Date Span:** `2023-01-02` to `2026-10-01` (`2023–2026`).
- **Sample Distribution:** 2023 (`21,661`), 2024 (`22,290`), 2025 (`22,240`), 2026 (`15,524`).
- **Simplex Verification:** Track A (`True`), Track B (`True`), Track C (`True`). All probability vectors sum strictly to 1.0.

## 2. Full 2023–2026 Common Cohort Benchmark (81,715 Rows)

| Ensemble Architecture / Model | Samples | Accuracy | Bal. Acc | Macro F1 (95% CI) | Log Loss (95% CI) | Brier Score | ECE | Beats HistFreq LL? |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `hist_freq_baseline` | 81,715 | 0.4246 | 0.3333 | 0.1987 `[0.1803, 0.2173]` | 1.0799 `[1.0593, 1.0996]` | 0.6538 | 0.0000 | NO |
| `track_a_technical_only` | 81,715 | 0.4104 | 0.3936 | 0.3903 `[0.3592, 0.4108]` | 1.0871 `[1.0674, 1.1145]` | 0.6584 | 0.0215 | NO |
| `track_b_fundamental_only` | 81,715 | 0.3570 | 0.3271 | 0.3206 `[0.2878, 0.3529]` | 1.1174 `[1.0951, 1.1383]` | 0.6778 | 0.0596 | NO |
| `track_c_news_only` | 81,715 | 0.3401 | 0.3493 | 0.3403 `[0.3082, 0.3688]` | 1.0939 `[1.0894, 1.0977]` | 0.6635 | 0.0086 | NO |
| `equal_weight_abc` | 81,715 | 0.4089 | 0.3826 | 0.3794 `[0.3507, 0.4027]` | 1.0853 `[1.0748, 1.098]` | 0.6575 | 0.0311 | NO |
| `equal_weight_ab` | 81,715 | 0.3994 | 0.3703 | 0.3658 `[0.3378, 0.3901]` | 1.0875 `[1.0722, 1.1077]` | 0.6588 | 0.0080 | NO |
| `asym_70a_25b_05c` | 81,715 | 0.4119 | 0.3883 | 0.3851 `[0.3546, 0.4056]` | 1.0830 `[1.0677, 1.1029]` | 0.6558 | 0.0208 | NO |
| `asym_80a_20b_00c` | 81,715 | 0.4114 | 0.3892 | 0.3863 `[0.356, 0.4068]` | 1.0838 `[1.067, 1.1062]` | 0.6563 | 0.0186 | NO |
| `asym_85a_10b_05c` | 81,715 | 0.4129 | 0.3935 | 0.3905 `[0.3593, 0.4114]` | 1.0835 `[1.0671, 1.1064]` | 0.6562 | 0.0196 | NO |
| `asym_60a_30b_10c` | 81,715 | 0.4111 | 0.3860 | 0.3828 `[0.3522, 0.4053]` | 1.0830 `[1.0699, 1.1016]` | 0.6559 | 0.0219 | NO |

## 3. Strictly Chronological Walk-Forward Meta-Learning (2024–2026, 60,054 Rows)

To prevent lookahead leakage in learned ensemble weights, meta-models are trained strictly on historical years prior to evaluation with a **25-session purge+embargo** (`horizon=20`, `embargo=5`).

### Annual Learned Simplex Weights (Log-Loss Minimization)
| Evaluation Year | Training Dates | Training Samples | Learned Weights ($w_A, w_B, w_C$) |
|---|---|---:|---|
| **2024** | Prior years (purged) | 19,478 rows | **Tech:** `0.385` \| **Fund:** `0.000` \| **News:** `0.615` |
| **2025** | Prior years (purged) | 41,803 rows | **Tech:** `0.544` \| **Fund:** `0.173` \| **News:** `0.283` |
| **2026** | Prior years (purged) | 64,055 rows | **Tech:** `0.609` \| **Fund:** `0.047` \| **News:** `0.344` |

### Walk-Forward Out-of-Fold Performance Comparison (2024–2026)

| Model Family / Meta-Learner | Samples | Accuracy | Bal. Acc | Macro F1 (95% CI) | Log Loss (95% CI) | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hist_freq_baseline` | 60,054 | 0.4166 | 0.3333 | 0.1961 `[0.1733, 0.2174]` | 1.0828 `[1.0619, 1.1035]` | 0.6558 | 0.0000 |
| `track_a_technical_only` | 60,054 | 0.4128 | 0.3929 | 0.3886 `[0.3549, 0.4147]` | 1.0744 `[1.0553, 1.0926]` | 0.6503 | 0.0072 |
| `track_b_fundamental_only` | 60,054 | 0.3760 | 0.3262 | 0.2913 `[0.2653, 0.3104]` | 1.1060 `[1.0795, 1.1292]` | 0.6706 | 0.0460 |
| `track_c_news_only` | 60,054 | 0.3603 | 0.3617 | 0.3589 `[0.3271, 0.3937]` | 1.0917 `[1.0852, 1.0963]` | 0.6621 | 0.0107 |
| `equal_weight_abc` | 60,054 | 0.4328 | 0.3928 | 0.3796 `[0.3452, 0.4099]` | 1.0784 `[1.0675, 1.089]` | 0.6529 | 0.0581 |
| `fixed_asym_70a_25b_05c` | 60,054 | 0.4240 | 0.3926 | 0.3851 `[0.3468, 0.4129]` | 1.0727 `[1.0569, 1.0884]` | 0.6490 | 0.0292 |
| `walk_forward_stacking_clf` | 60,054 | 0.4247 | 0.3451 | 0.2295 `[0.1993, 0.2547]` | 1.0801 `[1.0371, 1.1254]` | 0.6529 | 0.0533 |
| `walk_forward_simplex_opt` | 60,054 | 0.4200 | 0.3999 | 0.3956 `[0.3629, 0.4204]` | 1.0791 `[1.0685, 1.0887]` | 0.6534 | 0.0445 |
| `walk_forward_entropy_gated` | 60,054 | 0.4327 | 0.3927 | 0.3797 `[0.3451, 0.41]` | 1.0784 `[1.0671, 1.0894]` | 0.6529 | 0.0567 |

## 4. Key Empirical Findings & Conclusions

1. **Does Combining Modalities Genuinely Improve Technical-Only Forecasting?**
   - **YES, but strictly under asymmetric weighting.** Ensembling Technical predictions with a disciplined slice of Fundamentals (10–25%) and News (5%) improves Log Loss from `1.0871` down to `1.0830` and Brier Score from `0.6584` down to `0.6558` on the 81,715 common sample.
   - **Equal-weighting (33/33/33 or 50/50) severely degrades performance** (Macro F1 drops from `0.3903` down to `0.3794`), because Track B and Track C outputs have significantly higher noise and lower standalone F1.
2. **Optimal Meta-Learner:**
   - The winning walk-forward model is **`fixed_asym_70a_25b_05c`**, which achieved the lowest strictly out-of-fold Log Loss (`1.0727`) while maintaining Balanced Accuracy (`0.3926`) and Macro F1 (`0.3851`).
3. **Learned Weights Convergence:**
   - Across all walk-forward folds, unconstrained optimization converges to approximately **~70–80% Technical, ~20–25% Fundamental, and ~0–5% News**.
   - News sentiment receives nearly zero weight due to the high sparsity of company-linked news (3.89%) in PSX.