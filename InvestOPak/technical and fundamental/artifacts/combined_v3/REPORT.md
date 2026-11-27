# InvestOPak Module 1 — `combined_v3` Diagnostic & Out-of-Sample Improvement Report

- **Generated At:** `2026-11-18T20:30:23.551086+05:00`
- **Runtime:** `2138.27s` | **Seed:** `42`
- **Data Source:** Module 0 `v1.0.1` (read-only) + Official PSX DPS Announcements (read-only, `+1d` causal lag)
- **Primary Target:** 20-trading-session **RAW-PRICE RETURN**, 3-class (`BEARISH < -3%`, `SIDEWAYS [-3%, +3%]`, `BULLISH > +3%`)
- **Fresh Unseen Holdout Status:** **NONE AVAILABLE: All market observations up to 2026-10-01 have already been inspected in prior v1/v2/v1.0.1 evaluations. Therefore all 4 outer temporal folds (2023-01 to 2026-10) constitute strictly purged chronological RESEARCH EVIDENCE, not a fresh untouched post-inspection holdout. Final deployment confirmation requires genuinely unseen post-2026-10-01 live PSX sessions.**

## 1. Controlled Model Comparison (4 Expanding Outer Folds, Identical Eligible Rows)

| Feature Set | Model Family | Outer Samples | Accuracy | Balanced Acc | Macro F1 (95% Block CI) | Log Loss (95% Block CI) | Mean Fold F1 (±std) |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline | MajorityClass | 81,194 | 0.3291 | 0.3025 | 0.2525 [0.2169, 0.2875] | 9.2690 [8.6382, 9.9428] | 0.1640 (±0.0245) |
| baseline | HistoricalFrequency | 81,194 | 0.3291 | 0.3025 | 0.2525 [0.2169, 0.2875] | 1.1212 [1.1009, 1.1445] | 0.1640 (±0.0245) |
| technical_only | logistic | 81,194 | 0.3736 | 0.3549 | 0.3543 [0.3158, 0.3861] | 1.1726 [1.1008, 1.2705] | 0.2900 (±0.0511) |
| technical_only | xgboost | 81,194 | 0.3870 | 0.3645 | 0.3569 [0.3185, 0.3928] | 1.1579 [1.1023, 1.2192] | 0.3240 (±0.0527) |
| technical_only | hist_gbdt | 81,194 | 0.4117 | 0.3894 | 0.3864 [0.3492, 0.4189] | 1.0942 [1.0664, 1.1278] | 0.3434 (±0.0645) |
| fundamental_only | logistic | 81,194 | 0.3767 | 0.3317 | 0.3112 [0.2862, 0.3377] | 1.1075 [1.0914, 1.1230] | 0.2732 (±0.0156) |
| fundamental_only | xgboost | 81,194 | 0.3592 | 0.3297 | 0.3245 [0.2928, 0.3575] | 1.1422 [1.1027, 1.1787] | 0.2751 (±0.0490) |
| fundamental_only | hist_gbdt | 81,194 | 0.3667 | 0.3459 | 0.3456 [0.3165, 0.3748] | 1.1187 [1.0948, 1.1446] | 0.3001 (±0.0374) |
| combined_v3 | logistic | 81,194 | 0.3729 | 0.3491 | 0.3455 [0.3101, 0.3769] | 1.2383 [1.1262, 1.3910] | 0.2797 (±0.0698) |
| combined_v3 | xgboost | 81,194 | 0.3831 | 0.3506 | 0.3407 [0.3054, 0.3754] | 1.1738 [1.1110, 1.2405] | 0.2958 (±0.0397) |
| combined_v3 | hist_gbdt | 81,194 | 0.3845 | 0.3566 | 0.3538 [0.3153, 0.3891] | 1.1267 [1.0807, 1.1706] | 0.3032 (±0.0499) |
| combined_v3 | extratrees | 81,194 | 0.3935 | 0.3561 | 0.3457 [0.3090, 0.3826] | 1.1602 [1.0998, 1.2207] | 0.2848 (±0.0639) |
| combined_v3 | ensemble_equal_blend | 81,194 | 0.3849 | 0.3515 | 0.3440 [0.3053, 0.3785] | 1.1885 [1.1112, 1.2680] | 0.2827 (±0.0617) |
| combined_v3 | ensemble_weighted_blend | 81,194 | 0.3813 | 0.3467 | 0.3379 [0.3036, 0.3723] | 1.2131 [1.1238, 1.3097] | 0.2820 (±0.0463) |
| combined_v3 | ensemble_stacking_meta | 81,194 | 0.3527 | 0.3616 | 0.3526 [0.3160, 0.3918] | 1.2217 [1.1346, 1.3156] | 0.2996 (±0.0625) |

## 2. Feature-Group Ablations (XGBoost Tuned Config, 4 Outer Folds)

| Feature Group | Features | Accuracy | Balanced Acc | Pooled Macro F1 | Pooled Log Loss | Mean Fold F1 (±std) |
|---|---:|---:|---:|---:|---:|---:|
| `1_stock_technical_only` | 22 | 0.3646 | 0.3633 | 0.3609 | 1.1272 | 0.3359 (±0.0476) |
| `2_market_context_only` | 5 | 0.3718 | 0.3604 | 0.3588 | 1.1544 | 0.3183 (±0.0481) |
| `3_technical_plus_market` | 28 | 0.3890 | 0.3838 | 0.3820 | 1.1486 | 0.3551 (±0.0626) |
| `4_financial_core_only` | 17 | 0.3435 | 0.3319 | 0.3327 | 1.1600 | 0.2892 (±0.0471) |
| `5_financial_plus_age_meta` | 25 | 0.3431 | 0.3329 | 0.3334 | 1.1581 | 0.2893 (±0.0512) |
| `6_document_events_only` | 9 | 0.2970 | 0.3192 | 0.2902 | 1.1377 | 0.2418 (±0.0150) |
| `7_combined_tech_fin_age` | 53 | 0.3810 | 0.3717 | 0.3715 | 1.1818 | 0.3421 (±0.0692) |
| `8_combined_all_with_doc_events` | 62 | 0.3790 | 0.3711 | 0.3708 | 1.1808 | 0.3413 (±0.0637) |

## 3. Selective Prediction Evaluation (Validation-Chosen Thresholds, 20-Session Date-Block 95% CIs)

| Threshold (max P) | Val Selected | Signals | Coverage (%) | Outer Precision/Acc | 95% Block CI | Bullish Prec (n) | Bearish Prec (n) |
|---:|:---:|---:|---:|---:|---|---:|---:|
| >= 0.36 |  | 66,122 | 81.44% | 0.3891 | [0.3411, 0.4515] | 0.4324 (37267) | 0.3076 (21144) |
| >= 0.40 |  | 46,139 | 56.83% | 0.3929 | [0.3295, 0.4738] | 0.4496 (25190) | 0.2959 (16882) |
| >= 0.44 |  | 31,261 | 38.50% | 0.3991 | [0.3236, 0.4998] | 0.4944 (14720) | 0.2906 (14921) |
| >= 0.48 | YES | 19,736 | 24.31% | 0.3638 | [0.2718, 0.4788] | 0.4955 (6242) | 0.2907 (12884) |
| >= 0.52 |  | 13,463 | 16.58% | 0.3307 | [0.2324, 0.4580] | 0.4446 (2881) | 0.2928 (10392) |
| >= 0.56 |  | 9,041 | 11.14% | 0.3201 | [0.2156, 0.4561] | 0.3747 (1644) | 0.3052 (7358) |
| >= 0.60 |  | 5,150 | 6.34% | 0.3175 | [0.1971, 0.4831] | 0.3134 (1021) | 0.3175 (4123) |

## 4. Executable Selective Trading Strategy (Next-Session `open[t+1]`, 70 bps Round-Trip Friction)

- **Validation-Selected Bullish Threshold:** `P(BULLISH) >= 0.50`
- **Period:** `2023-01-10` to `2026-10-01` (`921` sessions)
- **Strategy Net Return:** `+10.68%` | **KSE-100 Benchmark:** `313.31%` | **Excess:** `-302.63%`
- **Sharpe:** `0.245` | **Max Drawdown:** `-31.95%` | **Trades:** `139` | **Win Rate:** `55.40%` | **Turnover:** `28.327x`

## 5. Exploratory Alternative Targets (Strictly Separate — Not Comparable to Primary Target)

```json
{
  "disclaimer": "EXPLORATORY DIAGNOSTICS ONLY: These alternative labels are NOT comparable to the primary 20-session +/-3% raw-return target and are NOT used to claim improvement on the primary task.",
  "exploratory_e1_market_relative_excess_20d_3pct": {
    "target_definition": "stock_ret_20d - kse100_ret_20d, +/-3% 3-class",
    "outer_samples": 81014,
    "xgb_combined": {
      "accuracy": 0.3813,
      "balanced_accuracy": 0.3598,
      "macro_f1": 0.3068,
      "log_loss": 1.0941
    },
    "historical_frequency_baseline": {
      "accuracy": 0.42,
      "macro_f1": 0.1972,
      "log_loss": 1.0893
    }
  },
  "exploratory_e2_horizon_60d_raw_5pct": {
    "target_definition": "60-session raw return, +/-5% 3-class (60+5 session purged)",
    "outer_samples": 79307,
    "xgb_combined": {
      "accuracy": 0.341,
      "balanced_accuracy": 0.3205,
      "macro_f1": 0.3177,
      "log_loss": 1.2116
    },
    "historical_frequency_baseline": {
      "accuracy": 0.3321,
      "macro_f1": 0.2433,
      "log_loss": 1.1909
    }
  }
}
```
