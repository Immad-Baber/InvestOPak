# HMM regime and GA: fixes and results (Dec 2026)

## Issues found and fixed

| # | Issue | Effect | Fix |
|---|---|---|---|
| 1 | Prices not adjusted for splits / bonus issues (148 jump days in 112 stocks, e.g. LUCK -79% on 2025-04-28) | Fake crashes in HMM inputs, fake "Bearish" in the walk-forward answer key, GA backtests losing 70-80% on split days | `backend/price_adjust.py`: moves beyond PSX circuit limits are treated as corporate actions and back-adjusted; used by HMM, walk-forward and GA (charts keep raw prices) |
| 2 | App showed a regime only after it lasted 5 days (min-run smoothing applied to today) | Label lagged every regime change: 42.7% accuracy vs 52.3% for the label actually tested | Smoothing is used for the chart history only; today's label is decided without it |
| 3 | When an HMM seed failed, `_fit_one` returned random-noise probabilities and still called them an HMM | Fake model output | Failed seeds are dropped; if all fail, a clearly labelled trend rule is used (`decision_source="trend_rule_fallback"`, `n_models=0`) |
| 4 | `config.DOCS_DIR` pointed at `InvestOPak/docs`, which does not exist | The app never loaded the saved GA genomes or the regime calibrator (silently fell back) | Resolves to the repository `docs/` folder; all readers/writers use it |
| 5 | Stale per-stock walk-forward files from stocks no longer in the data folder | Track record could show old-model numbers | Removed; only stocks in the new run remain |
| 6 | GA "choose on validation" picked the GA on the folds it was optimised on | Selection bias | Last 20% of the training period is held back for choosing between GA, presets and buy-and-hold |
| 7 | GA worker stored every backtest as covering "the last year" | Wrong period in the database | Uses the real holdout dates |
| 8 | Selftest GA check pointed at a ticker never optimised (always skipped) | GA integration never tested | Uses any saved result |
| 9 | `.gitignore` used an old folder name for walk-forward caches | Large cache/prediction files not ignored | Paths corrected |

## Regime accuracy (yearly walk-forward, labels from models trained only on earlier years)

Answer key: trend from 10 trading days before to 10 after each day, scaled by the stock's volatility.

| | Before | HMM alone (new) | Label the app now shows (HMM + stacker) |
|---|---|---|---|
| 432 stocks in both runs: accuracy | 55.6% | | **63.7%** |
| 432 stocks: kappa | 0.30 | | **0.40** |
| All 490 stocks tested: accuracy / kappa | | 53.1% / 0.28 | **62.5% / 0.41** |
| KSE-100: accuracy / kappa | 52.4% / 0.29 | 52.9% / 0.30 | **56.6% / 0.34** |
| Simple 20-day trend rule (stocks / KSE-100) | | | 52.5% / 54.8% |

The new label is more accurate on 427 of the 432 stocks. It reacts faster (median 1 day to catch a
regime change, vs 4 before) but changes label more often (about 21 flips per 100 days vs 9).

**What changed in the model:** HMM inputs now include 5- and 60-day trends (`HMM_FEATURES="trend_fast"`);
a multinomial logistic "stacker" turns today's HMM filtered probabilities plus the four trends into
the label. Each year's stacker is trained only on answers known before that year; the final one is
saved as `docs/walkforward/stocks/stacker.json` (market: `docs/walkforward/market/stacker.json`).

**Why about 60% is near the ceiling:** the answer key uses 10 days of future prices that no live
method can see. On a 41-stock sample, LightGBM and extra inputs (market trend, probability changes,
model agreement) did not beat the simple logistic stacker (59.5-59.8% vs 59.8%).

## GA (10 large stocks, untouched last 30% of each history, Sharpe ratio)

| | Mean holdout Sharpe |
|---|---|
| Old GA, unadjusted prices (as before) | 0.61 |
| New GA genome | 0.59 |
| **Strategy the system now recommends** (chosen on the held-back selection slice) | **0.79** |
| Buy-and-hold | 0.85 |

Long/flat technical rules did not beat buy-and-hold on this period (largely the 2023-2025 PSX rally).
The system now says so and recommends buy-and-hold (5 of 10 stocks) or a preset (2) when that did
better on data the GA never saw. Tried and not adopted because they made the holdout worse: an
"excess over buy-and-hold" fitness (the GA learned to stay out of the market), a stricter Bollinger
mean-reversion rule and a fast/slow EMA cross. The HMM regime filter gene is available (`--extras`)
but did not help consistently, so it is off by default.

## Regenerate

```bash
cd InvestOPak
python -m backend.walkforward --ticker KSE100 --out ../docs/walkforward/market
python -m backend.walkforward --all --jobs 4 --out ../docs/walkforward/stocks
python -m backend.ga --ticker HBL            # writes docs/ga_results/HBL.json
```
