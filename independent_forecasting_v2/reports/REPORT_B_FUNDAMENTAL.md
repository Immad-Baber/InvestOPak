# Report B — Independent Fundamental-Only Forecasting (`independent_forecasting_v2`)

- **Verified PIT Filings:** `1,037` unique canonical statements across `140` tickers (`884` distinct filings represented in the 365d eligible 20d panel of `105,766` carried market-day rows).
- **Forbidden Inputs Verified:** ZERO stock technicals, ZERO KSE-100 technicals, ZERO news, ZERO HMM
- **Accounting-Identity Recovery (`Equity = Assets - Liabilities`):** Recovered `652` previously missing equity rows strictly from verified PIT balance-sheet components (zero fabricated values).
  - `shareholders_equity` missingness: **`92.19%` → `29.32%`**
  - `ROE` missingness: **`71.26%` → `71.26%`**
- **PDF Recovery Audit (`368` PDFs):** `222` text-extractable, `146` scanned image-only (queued for manual review; OCR NOT silently accepted), `161` with detected financial pages, `17` text-PDF EPS candidates logged with page provenance in `data_v2/pdf_recovery_audit_368.csv`.

## 1. Accounting-Only vs Accounting + Valuation Models (2023–2026, 20-Session `±3%`)

| Feature Scope | Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Worst Yr F1 | Pooled Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `accounting_only` | `majority` | 81,990 | 0.3231 | 0.3010 | 0.2492 | 0.1606 | 0.1379 | 9.3510 |
| `accounting_only` | `hist_freq` | 81,990 | 0.3231 | 0.3010 | 0.2492 | 0.1606 | 0.1379 | 1.1185 |
| `accounting_only` | `logistic` | 81,990 | 0.3507 | 0.3117 | 0.2952 | 0.2494 | 0.2269 | 1.1086 |
| `accounting_only` | `xgboost` | 81,990 | 0.3483 | 0.3106 | 0.2950 | 0.2467 | 0.2079 | 1.1167 |
| `accounting_only` | `hist_gbdt` | 81,990 | 0.3561 | 0.3251 | 0.3187 | 0.2744 | 0.2600 | 1.1126 |
| `accounting_plus_valuation` | `logistic` | 81,990 | 0.3527 | 0.3135 | 0.2968 | 0.2517 | 0.2282 | 1.1088 |
| `accounting_plus_valuation` | `xgboost` | 81,990 | 0.3505 | 0.3127 | 0.2966 | 0.2548 | 0.2413 | 1.1138 |
| `accounting_plus_valuation` | `hist_gbdt` | 81,990 | 0.3566 | 0.3268 | 0.3204 | 0.2726 | 0.2572 | 1.1174 |

## 2. Continuous 20-Session Return Regression (Fundamental-Only, 2023–2026)

| Regressor | MAE (%) | RMSE (%) | R² | Directional Agreement (%) | Bias (%) |
|---|---:|---:|---:|---:|---:|
| `zero_return` | 8.8907 | 12.9920 | -0.0625 | 0.21% | -3.1509 |
| `historical_mean` | 9.0551 | 13.0578 | -0.0733 | 51.36% | -2.3754 |
| `ridge` | 10.9106 | 14.5448 | -0.3316 | 47.86% | +1.0797 |
| `xgboost_reg` | 10.9111 | 14.5820 | -0.3385 | 48.38% | +1.3535 |
| `hist_gbdt_reg` | 10.8028 | 14.4537 | -0.3150 | 50.96% | +1.1903 |

## 3. Staleness Policy Experiments (Full Eligible Cohort vs Common `<=90d` Intersection)

| Max Age | Eligible Rows | Distinct Eval Filings | Eligible Macro F1 | Eligible Log Loss | Common `<=90d` Rows | Common Macro F1 | Common Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `90d` | 36,948 | 747 | 0.3422 | 1.1283 | 36,948 | 0.3422 | 1.1283 |
| `180d` | 57,699 | 797 | 0.3309 | 1.1317 | 36,948 | 0.3284 | 1.1369 |
| `270d` | 70,281 | 800 | 0.3219 | 1.1195 | 36,948 | 0.3196 | 1.1242 |
| `365d` | 81,990 | 824 | 0.3198 | 1.1155 | 36,948 | 0.3157 | 1.1235 |

## 4. Fundamental Horizon Comparison (20d, 60d, 120d — Horizon-Specific Purging)

| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| `20d` | `[-3.0, 3.0]` | 25 | 81,990 | 0.3198 | 0.2492 | 1.1155 | 1.1185 |
| `60d` | `[-5.0, 5.0]` | 65 | 77,227 | 0.3339 | 0.2249 | 1.0891 | 1.1861 |
| `120d` | `[-8.0, 8.0]` | 125 | 70,322 | 0.3157 | 0.1808 | 1.1355 | 1.3967 |

## 5. Feature-Group Ablations (Track B, 2023–2026)

| Feature Group | Features | Accuracy | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |
|---|---:|---:|---:|---:|---:|
| `1_profitability` | 6 | 0.3661 | 0.3369 | 0.3282 | 1.0982 |
| `2_growth` | 6 | 0.3577 | 0.3176 | 0.2858 | 1.1184 |
| `3_financial_health` | 5 | 0.3442 | 0.3254 | 0.3164 | 1.1063 |
| `4_cash_flow` | 3 | 0.3459 | 0.3283 | 0.3170 | 1.1039 |
| `5_valuation_with_price` | 2 | 0.3469 | 0.3350 | 0.3322 | 1.0984 |
| `6_freshness_and_meta` | 11 | 0.3530 | 0.3188 | 0.2923 | 1.1151 |
| `7_accounting_only_all` | 36 | 0.3606 | 0.3246 | 0.2803 | 1.1168 |
| `8_all_fundamental_with_valuation` | 38 | 0.3544 | 0.3198 | 0.2767 | 1.1155 |
