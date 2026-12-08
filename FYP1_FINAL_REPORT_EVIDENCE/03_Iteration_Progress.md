# 03 — Feedback and Iteration Progress

## 1. Major Post-Mid-Evaluation Iterations

| Iteration / Change | Previous Implementation | Current Implementation | Evidence | Status | Remaining Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UI & Forecasting Lab** | Basic dashboard; TradingView widget; static mocks | Standardized sidebar, native candlestick + 20-pattern terminal, interactive `forecasting-lab.html`, auth pages | `a3e87ed9`, `1933af3d`, `47e2ac84` | **Completed** | Live Chrome DevTools rendering unverified on host |
| **Walk-Forward & Early-Stopping Leakage Fixes** | 20-row gap; random 15% early-stopping split | Trading-date purged `PurgedWalkForwardSplitter`; `early_stopping=False` + L2 regularization | `dataset_builder.py`, `ml_engine.py`, `FINAL_FYP1_FREEZE_REPORT.md` | **Completed & Verified** | — |
| **Regime `.bfill()` Fix & HMM Verification** | `.bfill()` lookahead in `model_registry.py` | Causal `.ffill().fillna(...)`; `hmmlearn==0.3.3` verified in Python `3.12.10` (`15/15` tests) | `model_registry.py`, `test_regime.py`, `test_walkforward.py` | **Completed & Verified** | `hmmlearn` wheel requires Python `<=3.12` on Windows |
| **Canonical 508-Equity Dataset & Production Retrain** | 4-stock `DEFAULT_UNIVERSE` / DB divergence (`481` vs `508`) | Deterministic 508-equity CSV snapshot (`1,159,893` samples, `use_postgres=False` for offline training) | `ml_engine.py`, `82ade351`, `41fe3b9f` | **Completed & Verified** | Operational PostgreSQL retains 4-bar histories for ~27 minor tickers |
| **Module 2 News Sentiment Integration** | Headline-only baseline | FinBERT (`60.4%` vs human labels, `+16.4%` over baseline), sector fallback, live news cache | `0233b9dc`, `fdc8b249`, `news.py` | **Completed (Frozen)** | Corpus is `99.4%` headline-only prior to FYP-2 |
| **PostgreSQL Auth & Profile** | No persistent user auth | `auth.py`, `migrate_auth.sql`, `auth.js`, `test_auth.py` | `47e2ac84` | **Completed** | Requires live SMTP config for OTP emails |
