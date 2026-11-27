# InvestOPak Module 1 — Technical + Fundamental ML Forecasting Report (Module 0 v1.0.1)

- **Generated At:** 2026-11-18T15:03:58.731791+05:00
- **Module 0 Data Version:** `v1.0.1` (read-only)
- **Random Seed:** `42`
- **Target Definition:** 20-trading-session **RAW-PRICE RETURN** (`BULLISH > +3%`, `SIDEWAYS [-3%, +3%]`, `BEARISH < -3%`)
- **Common Clean Cohort:** `105,000` rows across `97` tickers (`2016-08-09` to `2026-10-01`)
- **Chronological Split (Purged 20+5 sessions):** Train=`62,670` (`2016-08-09`..`2024-10-18`), Val=`18,233` (`2024-11-25`..`2025-09-22`), Test=`19,630` (`2025-10-28`..`2026-10-01`)

## 1. Final Comparison Table (Untouched Chronological Test Set — Common Eligible Cohort)

| Experiment | Test Samples | Macro F1 | Accuracy | Log Loss | Brier | ECE | MAE (%) | RMSE (%) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Technical-only | 19,630 | 0.3067 | 0.3690 | 1.0998 | 0.6679 | 0.0789 | 8.8594 | 12.3364 | -0.0350 |
| Fundamental-only | 19,630 | 0.2440 | 0.3522 | 1.0952 | 0.6648 | 0.0353 | 8.8188 | 12.2316 | -0.0175 |
| Combined | 19,630 | 0.2966 | 0.3619 | 1.1101 | 0.6749 | 0.0764 | 9.0660 | 12.4489 | -0.0540 |

## 2. Baseline Comparison (Same Untouched Test Set)

| Baseline | Macro F1 | Accuracy | Log Loss | Brier | MAE (%) | RMSE (%) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority Class | 0.1698 | 0.3417 | 9.0945 | 1.3166 | — | — | — |
| Historical Frequency | 0.1698 | 0.3417 | 1.0932 | 0.6632 | — | — | — |
| 20D Momentum Classifier | 0.3318 | 0.3330 | 1.0939 | 0.6636 | — | — | — |
| Zero-Return Regressor | — | — | — | — | 8.4992 | 12.1284 | -0.0004 |
| Historical Mean Regressor | — | — | — | — | 8.7264 | 12.2052 | -0.0131 |
| Momentum Persistence Regressor | — | — | — | — | 8.7748 | 12.2349 | -0.0181 |

## 3. Expanding-Window 4-Fold Walk-Forward Robustness

| Experiment | Mean Macro F1 (±std) | Mean Accuracy (±std) | Mean Log Loss | Mean MAE (%) | Mean RMSE (%) | Mean R² (±std) |
|---|---:|---:|---:|---:|---:|---:|
| Technical-only | 0.2828 (±0.0488) | 0.3776 (±0.0655) | 1.1255 | 9.4780 | 13.2848 | -0.1475 (±0.2006) |
| Fundamental-only | 0.2064 (±0.0501) | 0.3356 (±0.0334) | 1.1340 | 9.4959 | 13.3095 | -0.1448 (±0.1213) |
| Combined | 0.2684 (±0.0552) | 0.3843 (±0.0708) | 1.2183 | 9.9479 | 13.6240 | -0.2044 (±0.2047) |

## 4. Provisional Next-Session Financial Signal Backtest (Raw Prices — Research Only)

| Experiment | Net Return (%) | KSE-100 Return (%) | Excess vs KSE-100 (%) | Sharpe | Max DD (%) | Trades | Win Rate (%) | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Technical-only | -8.93 | 5.33 | -14.26 | -0.201 | -26.29 | 86 | 47.67 | 16.996 |
| Fundamental-only | 0.00 | 5.33 | -5.33 | 0.000 | 0.00 | 0 | 0.00 | 0.000 |
| Combined | 1.47 | 5.33 | -3.86 | 0.207 | -23.98 | 90 | 44.44 | 17.656 |
