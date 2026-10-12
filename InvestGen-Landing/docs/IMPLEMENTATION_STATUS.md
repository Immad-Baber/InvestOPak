# Technical engine implementation status

This status separates **code added** from **empirically validated output**. Code presence is not a claim that the model is profitable or predictive.

| Area | Status | Evidence / remaining work |
|---|---|---|
| CSV discovery and OHLCV normalization | Implemented | Audited 1,232 discovered symbols; 997 had non-empty price rows; 235 empty symbol partitions were found and now return an empty frame safely. See `data_quality_report.md`. |
| Technical indicators | Existing | RSI, MACD, Bollinger Bands, EMA, ADX, OBV, ATR and Stochastic remain in the existing indicator module. |
| HMM regime detection | Hardened in code | `detect(..., asof=...)` truncates first and uses a data-signature cache. Runtime tests are skipped in this environment because `hmmlearn` is unavailable here. |
| AIC/BIC state-count comparison | Implemented, not run | `python -m backend.model_selection --ticker TICKER --states 2 3 4`. Requires installed `hmmlearn`. Do not invent or pre-fill BIC values. |
| Walk-forward evaluation | Implemented, not run | `python -m backend.eval_regime --ticker TICKER --years 5 --step 20 --log`. Requires installed `hmmlearn` and sufficient ticker history. |
| Next-session backtester | Implemented and tested | `backend/backtest.py`; tests cover delay, prefix invariance, costs and a hand-calculated case. |
| Genetic Algorithm indicator optimiser | Expanded and tested | `backend/ga.py` searches RSI, MACD, EMA, Bollinger Bands, ADX, OBV, ATR and Stochastic families/parameters. Fitness uses chronological validation folds inside the training segment; the final 30% holdout is not used during evolution. Re-run command and current checked-in result: `docs/ga_results/LUCK.json` (10-member population, 8 generations, seed 42). The local LUCK CSV ends in 2015, so this is historical code-path evidence, not current-market evidence. |
| SQLite source-aware migration | Implemented in code | Adds `hit` and `source` columns when missing and distinguishes `(ticker, as_of, source)`. Back up an existing database before first start as a general precaution. |
| Frontend research workspace | Implemented | `technical-engine.html` reads `/api/health` and `/api/engine/status`; run FastAPI and open `/technical-engine.html`. |
| Integration validation | Partial | Python tests in this build: 13 passed, 3 HMM-dependent tests skipped because `hmmlearn` is absent from this execution environment. Install `backend/requirements.txt` in the local virtual environment and rerun. |

## Important modelling caveats

- The regime classifier is a **regime characterisation** tool, not a guaranteed price predictor.
- HMM state labels are ordered by fitted momentum; a low hit rate is a result to report, not hide.
- Walk-forward historical outcomes are stored separately from live, unresolved predictions.
- The data report shows a large number of extreme moves. Review corporate actions, source quality, and adjusted-price availability before interpreting model results.
- No state-count BIC values or real-ticker GA results were fabricated while the HMM dependency was unavailable.
