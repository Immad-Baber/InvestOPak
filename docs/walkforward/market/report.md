# HMM regime walk-forward test

**Question:** Does the HMM name the current market regime correctly?

**Method:** yearly walk-forward: the HMM is retrained each year on data up to 31 Dec of the previous year (expanding window); each test day is labelled with the filtered probability using only data up to that day.

**Answer key:** actual regime = trend from 10 trading days before to 10 days after the day, compared with 0.5 x the stock's normal 20-day move (from its past year of volatility): above = Bullish, below minus that = Bearish, otherwise Sideways.

Tickers tested: 1. Predictions: 5,152 (5,142 with a known answer), 2006-01-02 to 2026-10-27.

## How often was the regime label right?

| | HMM | Simple trend rule (past 20 days) | Always say the most common regime |
|---|---:|---:|---:|
| Accuracy | **56.6%** | 54.8% | 44.3% (Bullish) |
| Agreement beyond chance (Cohen's kappa, 0 = guessing, 1 = perfect) | **0.3389** | 0.3011 | 0 |

The HMM column is the label the app shows (HMM + walk-forward stacker). Plain HMM without the stacker: accuracy 52.9%, kappa 0.3034.

Balanced accuracy (average of per-regime catch rates): 55.8%. Label changes per 100 days: 14.25.

| Regime | days HMM said it | right when said | days it really was | caught when true |
|---|---:|---:|---:|---:|
| Bearish | 27.6% | 53.1% | 24.8% | 59.3% |
| Sideways | 33.9% | 40.8% | 30.9% | 44.8% |
| Bullish | 38.5% | 73.0% | 44.3% | 63.3% |

Confusion matrix (rows = HMM said, columns = actual regime from prices):

| HMM said | actual Bearish | actual Sideways | actual Bullish |
|---|---:|---:|---:|
| Bearish | 755 | 424 | 242 |
| Sideways | 437 | 712 | 594 |
| Bullish | 81 | 453 | 1,444 |

## Speed and consistency

* Real regime periods of 10+ days: 154; the HMM named 91.6% of them before they ended, after a median of 3.0 trading days.
* Real-time label = the live model's own hindsight label on 68.6% of days (hindsight labels vs answer key: 59.0%).
* Average volatility over the next 20 days after each label (annualised): Bearish 21.1%, Sideways 16.5%, Bullish 14.6%.

## Confidence: "chance this label is right"

Scored on 4,901 predictions (2007-01-03 to 2026-10-27); each year's calibrator saw only earlier years.

| Probability | Brier ↓ | Log loss ↓ | ECE ↓ | AUC ↑ | mean prob |
|---|---:|---:|---:|---:|---:|
| Raw HMM confidence | 0.3015 | 1.5949 | 0.1815 | 0.561 | 0.755 |
| Past accuracy (base rate) | 0.2479 | 0.6891 | 0.0727 | 0.5567 | 0.5017 |
| Platt scaling | 0.2498 | 0.6932 | 0.1103 | 0.5909 | 0.4701 |
| Platt + regime | 0.2315 | 0.6549 | 0.0833 | 0.6632 | 0.5136 |

## Year by year

| Year | stocks | HMM accuracy | simple rule | kappa | said Bull / Side / Bear | actually Bull / Side / Bear | Brier raw | Brier calibrated |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 2006 | 1 | 39.8% | 43.1% | 0.1074 | 2.1% / 48.1% / 49.8% | 34.8% / 34.0% / 31.1% | 0.5793 | n/a (first year) |
| 2007 | 1 | 32.8% | 50.0% | 0.0926 | 4.5% / 56.6% / 38.9% | 52.0% / 27.9% / 20.1% | 0.624 | 0.2336 |
| 2008 | 1 | 56.5% | 61.3% | 0.1951 | 2.0% / 19.4% / 78.6% | 13.7% / 37.5% / 48.8% | 0.3972 | 0.2487 |
| 2009 | 1 | 51.2% | 59.8% | 0.294 | 19.1% / 44.7% / 36.2% | 48.0% / 34.2% / 17.9% | 0.4559 | 0.2547 |
| 2010 | 1 | 64.0% | 65.6% | 0.408 | 48.8% / 40.0% / 11.2% | 53.6% / 27.2% / 19.2% | 0.3155 | 0.1968 |
| 2011 | 1 | 46.0% | 49.2% | 0.1549 | 27.8% / 47.2% / 25.0% | 24.6% / 46.8% / 28.6% | 0.496 | 0.2776 |
| 2012 | 1 | 63.0% | 68.3% | 0.1052 | 71.1% / 22.9% / 6.0% | 76.7% / 16.5% / 6.8% | 0.3188 | 0.1572 |
| 2013 | 1 | 49.0% | 57.1% | 0.191 | 40.9% / 18.2% / 40.9% | 66.8% / 17.4% / 15.8% | 0.4603 | 0.2048 |
| 2014 | 1 | 46.3% | 41.9% | 0.1893 | 24.0% / 51.6% / 24.4% | 52.4% / 35.4% / 12.2% | 0.4717 | 0.213 |
| 2015 | 1 | 61.0% | 47.8% | 0.4104 | 44.2% / 28.5% / 27.3% | 37.4% / 26.5% / 36.1% | 0.1971 | 0.2712 |
| 2016 | 1 | 62.1% | 71.8% | 0.2301 | 63.3% / 27.0% / 9.7% | 68.2% / 26.2% / 5.7% | 0.193 | 0.187 |
| 2017 | 1 | 51.8% | 41.8% | 0.2825 | 38.1% / 28.1% / 33.7% | 24.5% / 35.3% / 40.2% | 0.2293 | 0.2884 |
| 2018 | 1 | 54.1% | 43.5% | 0.3171 | 35.8% / 35.4% / 28.9% | 30.1% / 27.6% / 42.3% | 0.2136 | 0.2411 |
| 2019 | 1 | 66.8% | 69.2% | 0.4878 | 42.5% / 27.5% / 30.0% | 44.1% / 13.0% / 42.9% | 0.182 | 0.2101 |
| 2020 | 1 | 69.3% | 62.9% | 0.5095 | 53.8% / 24.7% / 21.5% | 46.6% / 28.3% / 25.1% | 0.1856 | 0.2205 |
| 2021 | 1 | 63.9% | 54.1% | 0.4455 | 39.8% / 38.1% / 22.1% | 27.1% / 50.4% / 22.5% | 0.2358 | 0.2885 |
| 2022 | 1 | 55.9% | 42.9% | 0.3378 | 33.2% / 33.2% / 33.6% | 18.6% / 42.5% / 38.9% | 0.2511 | 0.2859 |
| 2023 | 1 | 64.5% | 54.3% | 0.4032 | 56.3% / 24.9% / 18.8% | 53.1% / 29.4% / 17.5% | 0.1927 | 0.2144 |
| 2024 | 1 | 66.7% | 62.6% | 0.3282 | 65.5% / 23.6% / 11.0% | 67.1% / 22.8% / 10.2% | 0.1719 | 0.1845 |
| 2025 | 1 | 66.1% | 55.6% | 0.3822 | 58.5% / 31.4% / 10.1% | 58.5% / 31.9% / 9.7% | 0.2183 | 0.202 |
| 2026 | 1 | 57.1% | 45.8% | 0.3459 | 37.1% / 41.3% / 21.6% | 30.5% / 40.4% / 29.1% | 0.2088 | 0.2559 |

## Notes

* The answer key needs 10 trading days after a day, so the latest ~10 days are not scored yet.
* The first test year of each stock has no calibrator (nothing earlier to learn from).
* Neighbouring days share most of their answer window; the effective sample is roughly 1/20 of the row count.
* `calibrator.json` is fitted on all resolved predictions and is used by the live app's "adjusted chance".
