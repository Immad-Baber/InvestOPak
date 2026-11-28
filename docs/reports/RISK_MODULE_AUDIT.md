# Risk Module Audit (`InvestOPak` FYP1 Final)

**Audit Verdict**: **Partially Implemented** (Forecasting features & backtest metrics exist; **dedicated Investment Risk Assessment Module, Risk Score, and Risk API are MISSING**).

---

## 1. Metric-by-Metric Source-Code Inventory

| Risk Metric | Classification | Source File & Function / Line | Exact Formula / Implementation | Input Data & Parameters | Production Integration |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Historical Volatility** | **Implemented** *(Feature & Display only)* | `independent_forecasting_v2/src/stage4_features.py` (`vol_10d`, `vol_20d`, `vol_60d`); `InvestOPak/backend/model_registry.py:L617,L841` | Rolling std of daily returns; annualized in display as `vol_20d * sqrt(252) * 100.0` | `track_a_technical_panel.parquet` (`vol_20d`) | Exposed inside `explainability.technical_indicators.annualized_volatility_20d`; used as ML feature |
| **ATR & Normalized ATR** | **Implemented** | `InvestOPak/backend/indicators.py:L57-L63` (`atr`); `technical_engine.py:L74-L82` (`atr_14`, `atr_pct`); `recommender.py:L110-L118` | Wilder RMA (`ewm(alpha=1/n)`) of `max(H-L, \|H-C_{t-1}\|, \|L-C_{t-1}\|)`; `atr_pct = atr_14 / close * 100` | Daily OHLCV (`n=14` default) | Computed in `/api/stocks/{ticker}/analysis` & `technical_engine`; used in `conflicts.py:L101-L118` (`>= 1.4 * mean_atr`) |
| **Maximum Drawdown** | **Implemented** *(Backtest-only)* | `InvestOPak/backend/backtest.py:L17-L20` (`_metrics`); `ga.py:L139`; `production_decision/backtest_ranking.py` | `peak = equity.cummax(); dd = equity / peak - 1; dd.min()` | Strategy/portfolio equity curve | Used inside offline GA fitness (`ga.py`) & ranking backtests; **NOT computed for live stocks in Forecasting Lab** |
| **Market Beta** | **Partially Implemented** *(ML Feature + Synthetic Fallback)* | Real: `stage4_features.py:L50` (`rolling_beta_60d` in `track_a_technical_panel.parquet`). Synthetic: `data_loader.py:L510-L520` | Real: 60-day rolling `Cov(r_stock, r_kse) / Var(r_kse)`. Fallback: hardcoded sector map (`tech=1.2, bank=1.05, power=0.75, oil=0.95, else=0.90`) | `track_a_technical_panel.parquet` | Used inside ML models (`candidate_*.joblib`); **NOT exposed in live risk API or UI** |
| **Downside Deviation** | **Implemented** *(Feature-only)* / **Missing** *(Live API)* | `independent_forecasting_v2/src/stage4_features.py:L42` (`downside_vol_20d`) | Rolling 20-day standard deviation of negative daily returns (`r < 0`) | `track_a_technical_panel.parquet` | ML feature only; **NOT computed or exposed in live risk assessment** |
| **Liquidity Risk** | **Partially Implemented** *(Critic Prototype & Backtest Filter)* | `agents/critic_agent.py:L49-L57` (`liquidity_dry_up`); `production_decision/backtest_ranking.py:L35,L54-L57` | `critic_agent`: flags if 5D avg volume `< 0.35 * 60D avg volume`. `backtest_ranking`: excludes `median_vol < 50,000` | Daily `volume` series | **NOT connected to active `model_registry.py` or `/api/v2/forecasting-lab/analysis`** |
| **Value at Risk (VaR)** | **Missing** | None (`0` occurrences in `InvestOPak/backend/`) | — | — | Missing |
| **Expected Shortfall (CVaR)** | **Missing** | None (`0` occurrences in `InvestOPak/backend/`) | — | — | Missing |
| **Sharpe Ratio** | **Implemented** *(Backtest-only)* | `InvestOPak/backend/backtest.py:L16` (`_metrics`); `ga.py:L138` | `r.mean() / r.std(ddof=1) * sqrt(252)` (zero risk-free rate) | Backtest strategy returns | Used only for GA strategy optimization; **NOT exposed per-stock** |
| **Sortino Ratio** | **Missing** | None (`0` occurrences in `InvestOPak/backend/`) | — | — | Missing |

---

## 2. Forecasting Features vs. Investment Risk Assessment

- **Current State**: Risk variables (`vol_20d`, `downside_vol_20d`, `atr_14_pct`, `rolling_beta_60d`) are fed as **opaque inputs** into `HistGradientBoostingClassifier`, while `recommender.py:L16,L23` only accepts the **user's risk appetite** (`Conservative`, `Balanced`, `Aggressive`) to choose which technical indicators to draw.
- **Missing Dedicated Risk Layer**: There is **no** `risk_engine.py`, **no** composite 0–100 stock risk score, **no** risk tier classification (`Low / Moderate / High / Extreme`), and **no** `/api/stocks/{ticker}/risk` endpoint.

---

## 3. Recommended Minimum Risk Module for FYP1 Final (Zero Model Retraining)

Create a lightweight, deterministic `InvestOPak/backend/risk_engine.py` computed strictly from existing `stocks/{ticker}.csv` + `KSE100` closes (no ML retraining required):
1. **Tail Risk**: 95% Historical VaR (`percentile(r, 5)`) and Expected Shortfall / CVaR (`mean(r[r <= VaR_95])`) over 252 trading days.
2. **Drawdown & Volatility**: 252-day Maximum Drawdown, Annualized Volatility (`std * sqrt(252)`), Downside Deviation (`std(min(r, 0)) * sqrt(252)`), and Normalized ATR (`atr_14 / close`).
3. **Risk-Adjusted Return**: 252-day Sharpe & Sortino ratios (using Pakistan T-bill / KIBOR proxy or excess over KSE-100) + 60-day Market Beta vs `KSE100`.
4. **Liquidity Risk**: 20-day median PKR turnover (`close * volume`) + zero-volume session ratio over the last 60 sessions.
5. **Composite Risk Score (0–100) & Tier**: Weighted score mapping to `Low`, `Moderate`, `Elevated`, `High Risk`, exposed via `GET /api/stocks/{ticker}/risk` and embedded into `/api/v2/forecasting-lab/analysis`.
