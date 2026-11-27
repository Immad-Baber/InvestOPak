# Report A — Independent Technical-Only Multi-Year Forecasting (`independent_forecasting_v2`)

- **Data Version:** `v2.0.0-independent` (from read-only Module 0 `v1.0.1`)
- **Usable 20d Clean Coverage:** `204,469` observations across `102` effective tickers (`2002-10-17` to `2026-10-01`)
- **Forbidden Inputs Verified:** ZERO fundamentals, ZERO news, ZERO HMM
- **Multi-Year Expanding Evaluation:** `20` annual folds (`2007`–`2026`)
- **Best Classification Family:** `hist_gbdt` — Pooled Macro F1 **`0.3995`** (95% 20d-block CI `[0.3795, 0.4163]`), Log Loss **`1.0865`** (95% CI `[1.0762, 1.0981]`)

## 1. Data Cleaning & Corporate-Action Audit
- Total OHLCV bars: `230,414` | Duplicates: `0` | Nonpositive prices: `0` | High < Low: `0` | Zero-volume bars: `417` (`0.18%`)
- Flagged discontinuity bars (`|daily_ret| > 25%` or Module 0 anomaly): `269` (`83` matched near a corporate payout announcement).
- **Corporate-Action Verdict:** VERIFIED ADJUSTED PRICES UNAVAILABLE: kse100_corporate_payouts_2001_2026.csv contains 2,336 payout announcements with announcement_date ONLY (no ex-dates, no book-closure dates, no split/reverse-split ratio table). No adjustment factors were invented; raw_close is preserved and verified_adj_close is explicitly NaN.

## 2. Classification Models (20-Session `±3%` Raw Return, Expanding 2007–2026)

| Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Median Yr F1 | Worst Yr F1 | Std Yr F1 | Pooled Log Loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority` | 192,921 | 0.3517 | 0.3198 | 0.2209 | 0.1748 | 0.1814 | 0.1128 | 0.0339 | 8.9568 | 1.2966 |
| `hist_freq` | 192,921 | 0.3517 | 0.3198 | 0.2209 | 0.1748 | 0.1814 | 0.1128 | 0.0339 | 1.0980 | 0.6664 |
| `momentum_20d` | 192,921 | 0.3536 | 0.3296 | 0.2603 | 0.2015 | 0.1966 | 0.1128 | 0.0633 | 1.0959 | 0.6651 |
| `logistic` | 192,921 | 0.3864 | 0.3884 | 0.3845 | 0.3379 | 0.3552 | 0.2259 | 0.0406 | 1.0878 | 0.6595 |
| `xgboost` | 192,921 | 0.3978 | 0.3954 | 0.3956 | 0.3450 | 0.3520 | 0.1949 | 0.0523 | 1.0858 | 0.6579 |
| `hist_gbdt` | 192,921 | 0.4034 | 0.3996 | 0.3995 | 0.3561 | 0.3632 | 0.2300 | 0.0522 | 1.0865 | 0.6582 |
| `extratrees` | 192,921 | 0.3906 | 0.3945 | 0.3908 | 0.3485 | 0.3515 | 0.2154 | 0.0462 | 1.0845 | 0.6573 |
| `random_forest` | 192,921 | 0.3882 | 0.3848 | 0.3851 | 0.3408 | 0.3508 | 0.2290 | 0.0533 | 1.0928 | 0.6624 |

## 3. Continuous 20-Session Return Regression (Expanding 2007–2026)

| Regressor | Samples | MAE (%) | RMSE (%) | R² | Directional Agreement (%) | Bias (%) |
|---|---:|---:|---:|---:|---:|---:|
| `zero_return` | 192,921 | 8.1840 | 12.2773 | -0.0177 | 0.33% | -1.6201 |
| `historical_mean` | 192,921 | 8.2733 | 12.2174 | -0.0078 | 50.81% | -0.3122 |
| `ridge` | 192,921 | 8.4067 | 12.3037 | -0.0221 | 51.39% | +0.0131 |
| `xgboost_reg` | 192,921 | 8.3137 | 12.2730 | -0.0170 | 53.59% | -0.4097 |
| `hist_gbdt_reg` | 192,921 | 8.3294 | 12.2877 | -0.0194 | 53.43% | -0.3976 |

## 4. Expanding vs Rolling Windows (2013–2026 Common Evaluation Years)

| Window Strategy | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Worst Yr F1 | Std Yr F1 | Pooled Log Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `expanding` | 0.4118 | 0.4089 | 0.4087 | 0.3706 | 0.2659 | 0.0471 | 1.0827 |
| `rolling_3yr` | 0.4108 | 0.4054 | 0.4050 | 0.3579 | 0.2804 | 0.0448 | 1.0830 |
| `rolling_5yr` | 0.4126 | 0.4067 | 0.4057 | 0.3697 | 0.2901 | 0.0328 | 1.0829 |
| `rolling_10yr` | 0.4146 | 0.4089 | 0.4082 | 0.3669 | 0.2674 | 0.0414 | 1.0791 |

## 5. Ex-Post Multi-Regime Performance (Best Model — Retrospective Reporting Only)

| Regime Axis | Regime Label | Years | Mean Macro F1 | Min Macro F1 | Max Macro F1 |
|---|---|---:|---:|---:|---:|
| trend | `STRONG_BULL` | 10 | 0.3642 | 0.3050 | 0.4190 |
| trend | `STRONG_BEAR` | 2 | 0.2449 | 0.2300 | 0.2597 |
| trend | `SIDEWAYS_OR_MILD` | 8 | 0.3737 | 0.3275 | 0.4418 |
| volatility | `LOW_VOL` | 12 | 0.3748 | 0.3088 | 0.4418 |
| volatility | `HIGH_VOL` | 8 | 0.3280 | 0.2300 | 0.4190 |
| drawdown | `MAJOR_DRAWDOWN` | 10 | 0.3320 | 0.2300 | 0.4220 |
| drawdown | `NORMAL_DD` | 10 | 0.3802 | 0.3088 | 0.4418 |

## 6. Per-Year Results (2007–2026, Best Model)

| Year | KSE-100 Ret (%) | KSE-100 Vol (%) | Ex-Post Regime | Eval Samples | Accuracy | Macro F1 | Log Loss |
|---:|---:|---:|---|---:|---:|---:|---:|
| 2007 | 39.84 | 18.09 | `STRONG_BULL` / `LOW_VOL` | 3,846 | 0.3534 | 0.3337 | 1.0994 |
| 2008 | -57.09 | 27.63 | `STRONG_BEAR` / `HIGH_VOL` | 2,886 | 0.2325 | 0.2300 | 1.1927 |
| 2009 | 63.16 | 28.06 | `STRONG_BULL` / `HIGH_VOL` | 4,262 | 0.3135 | 0.3050 | 1.1447 |
| 2010 | 27.39 | 14.86 | `STRONG_BULL` / `LOW_VOL` | 4,436 | 0.3947 | 0.3956 | 1.0749 |
| 2011 | -4.23 | 16.16 | `SIDEWAYS_OR_MILD` / `LOW_VOL` | 4,365 | 0.3585 | 0.3569 | 1.0956 |
| 2012 | 49.84 | 11.29 | `STRONG_BULL` / `LOW_VOL` | 4,285 | 0.3543 | 0.3482 | 1.1095 |
| 2013 | 50.41 | 15.1 | `STRONG_BULL` / `LOW_VOL` | 4,422 | 0.3777 | 0.3756 | 1.0925 |
| 2014 | 25.47 | 13.05 | `STRONG_BULL` / `LOW_VOL` | 4,386 | 0.4033 | 0.3910 | 1.0887 |
| 2015 | 0.96 | 14.61 | `SIDEWAYS_OR_MILD` / `LOW_VOL` | 4,071 | 0.3893 | 0.3890 | 1.0892 |
| 2016 | 43.87 | 11.78 | `STRONG_BULL` / `LOW_VOL` | 3,471 | 0.3659 | 0.3088 | 1.0984 |
| 2017 | -16.1 | 18.17 | `STRONG_BEAR` / `HIGH_VOL` | 3,476 | 0.2618 | 0.2597 | 1.1421 |
| 2018 | -8.95 | 16.86 | `SIDEWAYS_OR_MILD` / `LOW_VOL` | 3,412 | 0.3391 | 0.3393 | 1.0989 |
| 2019 | 7.21 | 18.61 | `SIDEWAYS_OR_MILD` / `HIGH_VOL` | 3,455 | 0.4035 | 0.3808 | 1.0902 |
| 2020 | 5.69 | 24.25 | `SIDEWAYS_OR_MILD` / `HIGH_VOL` | 7,705 | 0.3570 | 0.3275 | 1.0953 |
| 2021 | 0.36 | 15.22 | `SIDEWAYS_OR_MILD` / `LOW_VOL` | 22,605 | 0.4500 | 0.4418 | 1.0762 |
| 2022 | -9.95 | 15.4 | `SIDEWAYS_OR_MILD` / `LOW_VOL` | 23,655 | 0.4507 | 0.4220 | 1.0519 |
| 2023 | 53.01 | 16.94 | `STRONG_BULL` / `LOW_VOL` | 23,815 | 0.4075 | 0.3957 | 1.1181 |
| 2024 | 78.04 | 18.29 | `STRONG_BULL` / `HIGH_VOL` | 24,330 | 0.4156 | 0.3696 | 1.0747 |
| 2025 | 48.75 | 20.5 | `STRONG_BULL` / `HIGH_VOL` | 23,896 | 0.4657 | 0.4190 | 1.0558 |
| 2026 | -6.57 | 29.64 | `SIDEWAYS_OR_MILD` / `HIGH_VOL` | 16,142 | 0.3311 | 0.3326 | 1.1007 |

## 7. Feature-Group Ablations (2015–2026) & Alternative Horizons / Targets (2018–2026)

| Feature Group | Features | Accuracy | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |
|---|---:|---:|---:|---:|---:|
| `1_stock_technical_only` | 40 | 0.3843 | 0.3843 | 0.3537 | 1.0856 |
| `2_market_context_only` | 10 | 0.4073 | 0.4062 | 0.3667 | 1.0864 |
| `3_price_trend_only` | 20 | 0.3806 | 0.3781 | 0.3472 | 1.0881 |
| `4_momentum_only` | 6 | 0.3672 | 0.3640 | 0.3385 | 1.0926 |
| `5_volatility_only` | 9 | 0.3710 | 0.3713 | 0.3536 | 1.0885 |
| `6_volume_only` | 5 | 0.3399 | 0.3377 | 0.3288 | 1.0981 |
| `7_all_technical_plus_market` | 50 | 0.4129 | 0.4093 | 0.3685 | 1.0823 |

### Alternative Horizons (Horizon-Specific Purging, 2018–2026)

| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| `5d` | `[-2.0, 2.0]` | 10 | 151,219 | 0.4138 | 0.1938 | 1.0732 | 1.0871 |
| `10d` | `[-2.5, 2.5]` | 15 | 150,553 | 0.4169 | 0.1760 | 1.0748 | 1.0992 |
| `20d` | `[-3.0, 3.0]` | 25 | 149,015 | 0.4134 | 0.2264 | 1.0804 | 1.0974 |
| `60d` | `[-5.0, 5.0]` | 65 | 142,975 | 0.3691 | 0.2011 | 1.0980 | 1.0994 |

### Alternative 20d Target Formulations (Separate Exploratory Comparisons, 2018–2026)

| Target Formulation | Samples | Model Acc | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| `volatility_adjusted_20d` | 149,015 | 0.4173 | 0.4143 | 0.1935 | 1.0814 | 1.0894 |
| `kse100_excess_20d_pm3pct` | 149,015 | 0.3989 | 0.3917 | 0.1911 | 1.0821 | 1.0874 |
| `cross_sectional_terciles_20d` | 149,015 | 0.3794 | 0.3752 | 0.1685 | 1.0892 | 1.0988 |

## 8. Benchmark Reference (`2023–2026` Subset)
- Track A best (`hist_gbdt`) on `2023–2026` full 102-ticker universe (`n = 88,183`): Accuracy **`41.15%`**, Pooled Macro F1 **`0.3906`**, Log Loss **`1.0861`**.
- Prior `combined_v3` `technical_only/hist_gbdt` reference (97-ticker common cohort, `n = 81,194`): Accuracy `41.17%`, Pooled Macro F1 `0.3864`, Log Loss `1.0942`. *(Different ticker cohort size & longer 2002–2022 training history; not strictly identical cohorts.)*
