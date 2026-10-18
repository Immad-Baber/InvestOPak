# HMM regime walk-forward test

**Question:** Does the HMM name the current market regime correctly?

**Method:** yearly walk-forward: the HMM is retrained each year on data up to 31 Dec of the previous year (expanding window); each test day is labelled with the filtered probability using only data up to that day.

**Answer key:** actual regime = trend from 10 trading days before to 10 days after the day, compared with 0.5 x the stock's normal 20-day move (from its past year of volatility): above = Bullish, below minus that = Bearish, otherwise Sideways.

Tickers tested: 1. Predictions: 5,132 (5,122 with a known answer), 2006-01-02 to 2026-09-29.

## How often was the regime label right?

| | HMM | Simple trend rule (past 20 days) | Always say the most common regime |
|---|---:|---:|---:|
| Accuracy | **52.4%** | 54.9% | 44.3% (Bullish) |
| Agreement beyond chance (Cohen's kappa, 0 = guessing, 1 = perfect) | **0.2895** | 0.3026 | 0 |

Balanced accuracy (average of per-regime catch rates): 53.2%. Label changes per 100 days: 8.03.

| Regime | days HMM said it | right when said | days it really was | caught when true |
|---|---:|---:|---:|---:|
| Bearish | 30.3% | 49.5% | 24.8% | 60.5% |
| Sideways | 39.9% | 37.4% | 30.9% | 48.2% |
| Bullish | 29.9% | 75.6% | 44.3% | 50.9% |

Confusion matrix (rows = HMM said, columns = actual regime from prices):

| HMM said | actual Bearish | actual Sideways | actual Bullish |
|---|---:|---:|---:|
| Bearish | 767 | 522 | 261 |
| Sideways | 426 | 763 | 853 |
| Bullish | 75 | 299 | 1,156 |

## Speed and consistency

* Real regime periods of 10+ days: 153; the HMM named 94.1% of them before they ended, after a median of 7.0 trading days.
* Real-time label = the live model's own hindsight label on 79.3% of days (hindsight labels vs answer key: 59.2%).
* Average volatility over the next 20 days after each label (annualised): Bearish 20.6%, Sideways 15.5%, Bullish 15.4%.

## Confidence: "chance this label is right"

Scored on 4,881 predictions (2007-01-03 to 2026-09-29); each year's calibrator saw only earlier years.

| Probability | Brier ↓ | Log loss ↓ | ECE ↓ | AUC ↑ | mean prob |
|---|---:|---:|---:|---:|---:|
| Raw HMM confidence | 0.4103 | 2.2701 | 0.4062 | 0.662 | 0.9374 |
| Past accuracy (base rate) | 0.2517 | 0.6967 | 0.0273 | 0.4725 | 0.5041 |
| Platt scaling | 0.2324 | 0.6574 | 0.0379 | 0.6507 | 0.4936 |
| Platt + regime | 0.2168 | 0.6225 | 0.0325 | 0.7071 | 0.4994 |

## Year by year

| Year | stocks | HMM accuracy | simple rule | kappa | said Bull / Side / Bear | actually Bull / Side / Bear | Brier raw | Brier calibrated |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 2006 | 1 | 38.2% | 43.1% | 0.0819 | 7.9% / 42.7% / 49.4% | 34.8% / 34.0% / 31.1% | 0.5621 | n/a (first year) |
| 2007 | 1 | 36.1% | 50.0% | 0.0997 | 16.0% / 48.8% / 35.2% | 52.0% / 27.9% / 20.1% | 0.5778 | 0.2236 |
| 2008 | 1 | 60.9% | 61.3% | 0.3053 | 3.2% / 35.1% / 61.7% | 13.7% / 37.5% / 48.8% | 0.351 | 0.2541 |
| 2009 | 1 | 54.1% | 59.8% | 0.285 | 37.0% / 41.5% / 21.5% | 48.0% / 34.2% / 17.9% | 0.4056 | 0.2175 |
| 2010 | 1 | 60.4% | 65.6% | 0.3605 | 46.4% / 36.4% / 17.2% | 53.6% / 27.2% / 19.2% | 0.3486 | 0.1999 |
| 2011 | 1 | 52.4% | 49.2% | 0.2532 | 24.2% / 47.6% / 28.2% | 24.6% / 46.8% / 28.6% | 0.4314 | 0.2717 |
| 2012 | 1 | 60.6% | 68.3% | 0.1642 | 61.9% / 29.7% / 8.4% | 76.7% / 16.5% / 6.8% | 0.329 | 0.1747 |
| 2013 | 1 | 59.9% | 57.1% | 0.2366 | 61.5% / 19.4% / 19.0% | 66.8% / 17.4% / 15.8% | 0.3396 | 0.1723 |
| 2014 | 1 | 41.9% | 41.9% | 0.1266 | 20.7% / 55.7% / 23.6% | 52.4% / 35.4% / 12.2% | 0.5108 | 0.2238 |
| 2015 | 1 | 49.0% | 47.8% | 0.2287 | 36.5% / 28.1% / 35.3% | 37.4% / 26.5% / 36.1% | 0.4394 | 0.2085 |
| 2016 | 1 | 69.3% | 71.8% | 0.4195 | 54.4% / 36.7% / 8.9% | 68.2% / 26.2% / 5.7% | 0.2732 | 0.173 |
| 2017 | 1 | 53.8% | 41.8% | 0.2738 | 16.1% / 25.7% / 58.2% | 24.5% / 35.3% / 40.2% | 0.3991 | 0.2351 |
| 2018 | 1 | 45.5% | 43.5% | 0.1703 | 30.9% / 28.5% / 40.6% | 30.1% / 27.6% / 42.3% | 0.4912 | 0.2575 |
| 2019 | 1 | 66.0% | 69.2% | 0.46 | 34.0% / 21.1% / 44.9% | 44.1% / 13.0% / 42.9% | 0.2859 | 0.198 |
| 2020 | 1 | 52.6% | 62.9% | 0.3255 | 12.8% / 58.6% / 28.7% | 46.6% / 28.3% / 25.1% | 0.4352 | 0.2116 |
| 2021 | 1 | 50.8% | 54.1% | 0.2009 | 11.1% / 55.3% / 33.6% | 27.1% / 50.4% / 22.5% | 0.4144 | 0.2547 |
| 2022 | 1 | 47.0% | 42.9% | 0.1516 | 15.8% / 49.8% / 34.4% | 18.6% / 42.5% / 38.9% | 0.4675 | 0.2611 |
| 2023 | 1 | 58.4% | 54.3% | 0.3318 | 45.7% / 33.1% / 21.2% | 53.1% / 29.4% / 17.5% | 0.3573 | 0.1929 |
| 2024 | 1 | 54.5% | 62.6% | 0.2165 | 47.6% / 37.0% / 15.4% | 67.1% / 22.8% / 10.2% | 0.3868 | 0.1829 |
| 2025 | 1 | 38.7% | 55.6% | 0.0642 | 21.4% / 64.9% / 13.7% | 58.5% / 31.9% / 9.7% | 0.5465 | 0.2024 |
| 2026 | 1 | 49.7% | 48.1% | 0.2306 | 17.6% / 40.4% / 42.0% | 28.4% / 42.1% / 29.5% | 0.4225 | 0.2228 |

## Notes

* The answer key needs 10 trading days after a day, so the latest ~10 days are not scored yet.
* The first test year of each stock has no calibrator (nothing earlier to learn from).
* Neighbouring days share most of their answer window; the effective sample is roughly 1/20 of the row count.
* `calibrator.json` is fitted on all resolved predictions and is used by the live app's "adjusted chance".
