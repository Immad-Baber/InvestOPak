# HMM regime walk-forward test

**Question:** Does the HMM name the current market regime correctly?

**Method:** yearly walk-forward: the HMM is retrained each year on data up to 31 Dec of the previous year (expanding window); each test day is labelled with the filtered probability using only data up to that day.

**Answer key:** actual regime = trend from 10 trading days before to 10 days after the day, compared with 0.5 x the stock's normal 20-day move (from its past year of volatility): above = Bullish, below minus that = Bearish, otherwise Sideways.

Tickers tested: 1. Predictions: 5,132 (5,122 with a known answer), 2006-01-02 to 2026-09-29.

## How often was the regime label right?

| | HMM | Simple trend rule (past 20 days) | Always say the most common regime |
|---|---:|---:|---:|
| Accuracy | **41.2%** | 54.9% | 44.3% (Bullish) |
| Agreement beyond chance (Cohen's kappa, 0 = guessing, 1 = perfect) | **0.0916** | 0.3026 | 0 |

Balanced accuracy (average of per-regime catch rates): 39.4%. Label changes per 100 days: 6.06.

| Regime | days HMM said it | right when said | days it really was | caught when true |
|---|---:|---:|---:|---:|
| Bearish | 16.5% | 39.5% | 24.8% | 26.3% |
| Sideways | 43.0% | 32.2% | 30.9% | 44.8% |
| Bullish | 40.5% | 51.6% | 44.3% | 47.1% |

Confusion matrix (rows = HMM said, columns = actual regime from prices):

| HMM said | actual Bearish | actual Sideways | actual Bullish |
|---|---:|---:|---:|
| Bearish | 334 | 223 | 289 |
| Sideways | 583 | 709 | 911 |
| Bullish | 351 | 652 | 1,070 |

## Speed and consistency

* Real regime periods of 10+ days: 153; the HMM named 60.1% of them before they ended, after a median of 5.0 trading days.
* Real-time label = the live model's own hindsight label on 82.4% of days (hindsight labels vs answer key: 44.0%).
* Average volatility over the next 20 days after each label (annualised): Bearish 24.9%, Sideways 16.8%, Bullish 14.0%.

## Confidence: "chance this label is right"

Scored on 4,881 predictions (2007-01-03 to 2026-09-29); each year's calibrator saw only earlier years.

| Probability | Brier ↓ | Log loss ↓ | ECE ↓ | AUC ↑ | mean prob |
|---|---:|---:|---:|---:|---:|
| Raw HMM confidence | 0.5438 | 3.3933 | 0.5426 | 0.5279 | 0.9585 |
| Past accuracy (base rate) | 0.2462 | 0.6856 | 0.0442 | 0.483 | 0.4374 |
| Platt scaling | 0.246 | 0.6854 | 0.0525 | 0.4879 | 0.4358 |
| Platt + regime | 0.2473 | 0.6888 | 0.0631 | 0.539 | 0.4348 |

## Year by year

| Year | stocks | HMM accuracy | simple rule | kappa | said Bull / Side / Bear | actually Bull / Side / Bear | Brier raw | Brier calibrated |
|---|---:|---:|---:|---:|---|---|---:|---:|
| 2006 | 1 | 34.4% | 43.1% | 0.0263 | 17.0% / 31.5% / 51.4% | 34.8% / 34.0% / 31.1% | 0.5967 | n/a (first year) |
| 2007 | 1 | 57.4% | 50.0% | 0.2769 | 55.7% / 40.6% / 3.7% | 52.0% / 27.9% / 20.1% | 0.393 | 0.3378 |
| 2008 | 1 | 50.0% | 61.3% | 0.2688 | 42.3% / 20.6% / 37.1% | 13.7% / 37.5% / 48.8% | 0.4799 | 0.3164 |
| 2009 | 1 | 48.0% | 59.8% | 0.2623 | 10.2% / 52.4% / 37.4% | 48.0% / 34.2% / 17.9% | 0.4705 | 0.2715 |
| 2010 | 1 | 55.2% | 65.6% | 0.1655 | 72.4% / 27.6% / 0.0% | 53.6% / 27.2% / 19.2% | 0.431 | 0.2498 |
| 2011 | 1 | 44.0% | 49.2% | 0.0431 | 5.7% / 71.8% / 22.6% | 24.6% / 46.8% / 28.6% | 0.5272 | 0.2527 |
| 2012 | 1 | 16.9% | 68.3% | 0.0019 | 0.4% / 99.6% / 0.0% | 76.7% / 16.5% / 6.8% | 0.8232 | 0.2006 |
| 2013 | 1 | 51.0% | 57.1% | 0.1465 | 51.0% / 49.0% / 0.0% | 66.8% / 17.4% / 15.8% | 0.4528 | 0.2051 |
| 2014 | 1 | 47.1% | 41.9% | 0.0278 | 66.3% / 29.3% / 4.5% | 52.4% / 35.4% / 12.2% | 0.4754 | 0.2391 |
| 2015 | 1 | 42.6% | 47.8% | 0.1246 | 63.9% / 26.1% / 10.0% | 37.4% / 26.5% / 36.1% | 0.5392 | 0.2563 |
| 2016 | 1 | 62.5% | 71.8% | 0.1107 | 75.4% / 24.6% / 0.0% | 68.2% / 26.2% / 5.7% | 0.3583 | 0.2274 |
| 2017 | 1 | 36.5% | 41.8% | 0.0601 | 34.1% / 48.2% / 17.7% | 24.5% / 35.3% / 40.2% | 0.6019 | 0.2629 |
| 2018 | 1 | 29.3% | 43.5% | -0.0216 | 40.2% / 45.1% / 14.6% | 30.1% / 27.6% / 42.3% | 0.6322 | 0.2586 |
| 2019 | 1 | 10.9% | 69.2% | -0.1397 | 13.4% / 70.9% / 15.8% | 44.1% / 13.0% / 42.9% | 0.8213 | 0.1686 |
| 2020 | 1 | 47.4% | 62.9% | 0.2054 | 35.5% / 34.3% / 30.3% | 46.6% / 28.3% / 25.1% | 0.4724 | 0.246 |
| 2021 | 1 | 31.1% | 54.1% | -0.0583 | 52.0% / 36.1% / 11.9% | 27.1% / 50.4% / 22.5% | 0.6322 | 0.2598 |
| 2022 | 1 | 21.9% | 42.9% | -0.1302 | 47.8% / 45.8% / 6.5% | 18.6% / 42.5% / 38.9% | 0.7281 | 0.2336 |
| 2023 | 1 | 41.6% | 54.3% | 0.0182 | 51.8% / 38.8% / 9.4% | 53.1% / 29.4% / 17.5% | 0.5398 | 0.2319 |
| 2024 | 1 | 42.3% | 62.6% | -0.0086 | 50.8% / 29.3% / 19.9% | 67.1% / 22.8% / 10.2% | 0.5386 | 0.2255 |
| 2025 | 1 | 56.0% | 55.6% | 0.2747 | 43.1% / 39.1% / 17.7% | 58.5% / 31.9% / 9.7% | 0.4006 | 0.2502 |
| 2026 | 1 | 39.3% | 48.1% | 0.0719 | 17.6% / 40.4% / 42.0% | 28.4% / 42.1% / 29.5% | 0.5645 | 0.2558 |

## Notes

* The answer key needs 10 trading days after a day, so the latest ~10 days are not scored yet.
* The first test year of each stock has no calibrator (nothing earlier to learn from).
* Neighbouring days share most of their answer window; the effective sample is roughly 1/20 of the row count.
* `calibrator.json` is fitted on all resolved predictions and is used by the live app's "adjusted chance".
