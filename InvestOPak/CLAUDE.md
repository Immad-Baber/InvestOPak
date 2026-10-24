# InvestOPak: context for Claude Code
FYP: AI-guided, human-in-the-loop PSX stock analysis. I (Manahil) own: data validation, HMM regime detection (walk-forward), GA-lite indicator tuning, backtesting.
Stack: Python 3.13, FastAPI, pandas, numpy, hmmlearn, SQLite. Frontend is static HTML in the repo root (do not edit screener-demo.html; Immad owns it).

## Layout
backend/data_loader.py  CSV loading (single-stock files or multi-stock file with Symbol column), cleaning
backend/indicators.py   RSI, MACD, Bollinger, EMA, ADX, OBV, ATR, Stochastic (+ PRESETS short/medium/long)
backend/regime.py       ensemble of 5 GaussianHMMs (3 states), soft vote, smoothing; detect(ticker, df)
backend/recommender.py  regime -> indicator recommendation
backend/storage.py      SQLite: predictions, decisions
backend/service.py, main.py   API
backend/selftest.py     quick self-check (python -m backend.selftest)
tests/                  pytest files (to be created)
docs/                   reports and saved results

## Rules
- Honest wording: "regime detection/characterisation", never "market prediction". Report GA results even if GA loses.
- NO look-ahead: anything computed "as of" date T may only use rows with date <= T. Signals are computed at the close of day t and traded on day t+1.
- Deterministic: fixed seeds; same input -> same output.
- Do not rename existing public functions; extend them. Keep behaviour unchanged when new parameters are not given.
- Small, readable code with comments that explain WHY. I must be able to explain every line to examiners.
- Always: plan first, wait for my approval, then edit. After editing run `python -m pytest -q` and show me the result.
- Windows: use `python -m ...`, never bare `pip`/`uvicorn`.
- Conventional commit messages (feat(ga): ..., data(psx): ..., test(regime): ...). Do not commit unless I say so.
```

---
## 4. Prompts (paste one at a time, in this order)

### Prompt 1: data validation report (Priority 1.1)
```
Read CLAUDE.md, backend/data_loader.py and backend/check_data.py. Plan first, wait for my OK.
Task:
1. `python -m backend.check_data --report docs/data_quality_report.md` must also write a markdown report: a summary table (ticker, rows, first date, last date, extreme moves >15%, gaps >10 days, zero-volume days, status OK/WARN/FAIL) plus a list of skipped files with reasons. WARN = extreme moves >5; FAIL = too few rows or unreadable.
2. Loader errors must be clear and must not crash the whole scan: empty file, missing Date or Close column, fewer than MIN_HISTORY_ROWS rows after cleaning, more than 20% unparseable dates. One bad file is reported, the rest still load.
3. Create tests/test_data_loader.py (pytest, tmp_path CSVs): single-stock file, multi-stock file with a Symbol column, DD/MM/YYYY dates, numbers with commas, zero open/high/low, empty file, missing column, too few rows.
Do not change public function names. Run pytest and show the output.
```
Then run it on your real data, open the report, and note every WARN ticker (probably splits or bonus issues). Tell Immad which files need fixing.

### Prompt 2: walk-forward `asof` (Priority 1.2 + test_regime)
```
Read CLAUDE.md and backend/regime.py. Plan first, wait for my OK.
Task: add walk-forward support. detect(ticker, df, asof=None): when asof is given, truncate df to rows with index <= asof BEFORE computing features, standardisation, HMM fitting, posteriors and smoothing, so nothing after asof can influence the result. Cache key is (ticker, asof) (asof=None means the latest date). Behaviour with asof=None must stay identical to today.
Then create tests/test_regime.py with synthetic data: (a) planted regimes are recovered well above the 33% chance level; (b) same data and seed give identical labels; (c) appending future rows does NOT change detect(asof=T) (compare labels and probabilities exactly); (d) too little history raises ValueError.
Finally explain in plain words why predict_proba on data up to asof gives a proper estimate for the last day, and what is still imperfect in the labels of earlier days.
```
Know this answer for the viva: for the last day, the forward-backward pass has no future data to use, so it is exactly the filtered estimate. Earlier days inside the window still use data up to `asof`, which is fine because we only score the last day.

### Prompt 3: BIC for 2/3/4 states (Priority 1.3)
```
Read CLAUDE.md and backend/regime.py. Plan first.
Create backend/model_selection.py: `python -m backend.model_selection --ticker X --states 2 3 4`. Use the same features and standardisation as regime.py (reuse _features, do not duplicate), 5 seeds per k keeping the best log-likelihood. Print log-likelihood, number of free parameters, BIC and AIC (hmmlearn GaussianHMM has .bic(X) and .aic(X)). Add --tickers A B C to run several and write docs/hmm_state_selection.md with a table and an empty paragraph for me to fill in.
Do not hide the result if BIC prefers more than 3 states; I will explain honestly.
```
Your paragraph for "why 3": BIC may favour more states on long, noisy data. We still use 3 because the states must be interpretable for the user (bullish, sideways, bearish), more states split the data into small, unstable regimes, and the regime only drives indicator choice. State the BIC numbers you actually got.

### Prompt 4: `eval_regime` + logging (Priority 1.4). Hand off to Taha tonight.
```
Read CLAUDE.md, backend/regime.py, backend/storage.py. Plan first.
Create backend/eval_regime.py: `python -m backend.eval_regime --ticker X [--years 5] [--step 20] [--horizon 20] [--log]`.
- As-of dates: every 20 trading days over the last ~5 years, leaving 20 days at the end so outcomes exist.
- For each as-of date T: regime and confidence = detect(asof=T) using only data <= T. Outcome = close[T+20 trading days] / close[T] - 1 (future data is used ONLY for the outcome).
- Hit definition (constants at top of file, documented): Bullish -> forward return > 0; Bearish -> < 0; Sideways -> abs(forward return) < 3%.
- Baseline at the same dates: 200-day SMA rule (close > SMA200 = Bullish, else Bearish): hit rate and flip rate.
- Print: per regime (n, mean forward return, hit rate), overall hit rate, flip rate per 100 steps for HMM vs SMA200 baseline.
- With --log: insert rows into predictions (ticker, as_of, regime, confidence, fwd_return_20d, hit, resolved=1, source='walkforward'). Add columns `hit INTEGER` and `source TEXT NOT NULL DEFAULT 'live'` with a safe migration for an existing database (ALTER TABLE only if the column is missing) and change the unique key to (ticker, as_of, source). Update storage.py accordingly; the live /analysis logging must keep working.
- Also save docs/eval_regime/X.json. Print progress; each fit takes a few seconds so allow a bigger --step for quick runs.
Add tests with a tiny synthetic series: no future data is used for the regime; hit rule works on hand-made cases.
```
Run it for 5 to 10 tickers with `--log`, then message Taha: "predictions table has N resolved walk-forward rows for these tickers; `hit` = definition above, `confidence` = ensemble posterior." That is his calibration input.

### Prompt 5: backtest (Priority 2, part 1)
```
Read CLAUDE.md and backend/indicators.py. Plan first.
Create backend/backtest.py:
- run_backtest(df, signal, cost=0.0025): signal is a 0/1 Series computed at the close of day t; the position is held from day t+1 (shift by one day). Charge cost on every position change. Return a dict: total_return, annualised_return, sharpe (daily returns, sqrt(252), risk-free 0), max_drawdown, n_trades, exposure, and the equity curve.
- buy_and_hold(df) with the same metrics.
Create tests/test_backtest.py: (1) no look-ahead: a signal that equals "tomorrow goes up" must be traded with a one-day delay, so the backtest cannot show impossible profits; truncating future rows must not change earlier equity values; (2) zero trades gives zero return and zero drawdown; (3) costs reduce return; (4) a tiny hand-calculated example matches exactly.
```

### Prompt 6: GA-lite (Priority 2, part 2). Start today, finish Monday.
```
Read CLAUDE.md, backend/indicators.py (rsi, macd, ema, PRESETS) and backend/backtest.py. Plan first. Reuse the indicator functions; do not re-implement them.
Create backend/ga.py.
Genome: rsi_period 5-30, rsi_lower 15-40, rsi_upper 60-85, macd_fast 5-15, macd_slow 20-40, macd_signal 5-12, ema_period 10-100, plus 3 inclusion bits (rsi, macd, ema).
Strategy: each included indicator votes long (1) or flat (0): RSI mean reversion (enter long when RSI < lower, stay long until RSI > upper); MACD: macd > signal; EMA: close > EMA. Long when a majority of included indicators vote long (tie = flat).
repair(genome): clip to bounds, round integers, ensure macd_fast < macd_slow, rsi_upper - rsi_lower >= 20, at least one inclusion bit set.
GA: population 30, 20 generations, tournament k=3, uniform crossover, Gaussian mutation (sigma = 10% of the range, per-gene probability 0.2) and bit flip 0.1, 2 elites, numpy default_rng with fixed seed 42.
Fitness = Sharpe on the first 70% of the data (train) minus 0.1 per included indicator; fitness -5 if fewer than 5 trades in train.
Evaluate on the last 30% (test): GA best vs the fixed presets short/medium/long (same voting rule) vs buy-and-hold: return, Sharpe, max drawdown, trades.
CLI: `python -m backend.ga --ticker X [--generations 20 --pop 30 --seed 42]` writes docs/ga_results/X.json with: per-generation best and mean fitness (for a fitness curve), best genome, train and test metrics for all three strategies, and a plain `verdict` string that states honestly whether the GA beat the presets and buy-and-hold on test.
Create tests/test_ga.py: determinism (same seed, same result), elitism (best fitness never decreases), repair constraints always hold, too little data raises a clear error.
```
Agree the JSON shape with Immad today (dependency 6), because his "Under the hood" panel reads it. Send him the key names from `docs/ga_results/X.json` as soon as the first run works.

### Prompt 7: explain-it drill (do after every prompt)
```
Walk me through the diff you just made, line by line, in plain language. Then ask me 5 questions an examiner could ask about it and wait for my answers. Correct me where I am wrong.
```

---
## 5. Definitions to agree with Taha and Immad tonight

- **hit:** Bullish -> forward 20d return > 0; Bearish -> < 0; Sideways -> abs(return) < 3%.
- **confidence:** ensemble HMM posterior (0 to 1) of the predicted regime at the as-of date. It is not yet calibrated.
- **source:** `walkforward` (resolved, from `eval_regime`) or `live` (from the API, unresolved).
- **Report wording:** "regime characterisation". If the hit rate is near 50% or the GA loses to buy-and-hold on test, say so. That is a valid, honest result.

---
## 6. Research bullets for Taha (send by noon, one page)

Write these in your own words. Taha must verify that every citation exists with correct authors and venue, and drop any he cannot verify, so tell him which ones come from the proposal and which you read yourself.

**HMM**
- A hidden Markov model assumes the market is in one of a few unobserved states (e.g. calm/trending/volatile); each state produces returns with its own mean and variance, and the state switches with fixed probabilities. Fitted with EM (Baum-Welch).
- Regime switching in economics goes back to Hamilton (1989); Guidolin and Timmermann studied multivariate regime switching for asset allocation (both listed in the proposal).
- The proposal also cites an ensemble-HMM idea (Gupta et al. 2025, SSRN preprint): several models vote to reduce overfitting. Check it exists before citing.
- Our design: 3 states, features = return, 10-day volatility, 20-day momentum, 5 seeds, soft voting, minimum regime length of 5 days.
- Method risk: using future data to label the past (look-ahead). We fit walk-forward with `asof` and score only on later data.
- State count: BIC/AIC compare model fit with a complexity penalty; 3 chosen for interpretability and stability (use your real BIC numbers).
- Baseline: 200-day SMA rule; compare hit rate and flip rate.

**GA**
- A GA keeps a population of candidate parameter sets, selects good ones (tournament), recombines them (crossover), perturbs them (mutation) and keeps the best (elitism).
- The proposal cites Liu et al. (2026, memetic GA for indicator selection and tuning) and Long (2024 thesis, genetic programming). Verify both before citing.
- Main risk: overfitting to history. Controls: chronological 70/30 train/test split, complexity penalty, minimum-trades rule, fixed seed, report test results even if GA loses.
- Backtest realism: signal at close of t, trade at t+1, 0.25% cost per trade.

---
## 7. Done-today checklist

- [ ] `docs/data_quality_report.md` generated from the real CSVs
- [ ] `detect(asof=...)` works, `tests/test_regime.py` green (including "appending future rows changes nothing")
- [ ] `docs/hmm_state_selection.md` has BIC numbers
- [ ] `eval_regime --log` run for 5-10 tickers; Taha told
- [ ] research bullets sent to Taha
- [ ] `backtest.py` + tests green
- [ ] `ga.py` runs end to end for one ticker, JSON shape sent to Immad
- [ ] at least 5 small commits today, each one explained by you
- [ ] your own Ch. 8.7 tool-disclosure paragraph started
