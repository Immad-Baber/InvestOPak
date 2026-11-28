# InvestOPak — Dedicated Investment Risk Engine Implementation (FYP1 Final)

**Module:** `InvestOPak/backend/risk_engine.py`  
**Endpoint:** `GET /api/stocks/{ticker}/risk?as_of_date=YYYY-MM-DD`  
**Methodology Version:** `1.0.0-fyp1-heuristic`

---

## 1. Purpose & Architectural Separation
During the FYP1 Mid audit, risk-related indicators (such as 20D volatility or ATR) existed only as internal forecasting features or technical chart overlays. For FYP1 Final, `risk_engine.py` implements a **dedicated, point-in-time Investment Risk Engine** independent of the forecasting checkpoints (`candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`).

---

## 2. Implemented Risk Metrics (15 Core Metrics)
All metrics are computed strictly on price/volume history truncated to `trading_date <= as_of_date` (zero look-ahead leakage):

1. **Annualized Volatility (20D / 60D / 252D)**: `std(log_returns, ddof=1) * sqrt(252) * 100`
2. **Average True Range (14D ATR & NATR%)**: Wilder's 14-day ATR and `NATR = (ATR_14 / Close_t) * 100`
3. **Maximum Drawdown (252D)**: `min((Close / cummax(Close)) - 1) * 100`
4. **Market Beta (60D vs KSE-100)**: `cov(R_stock, R_kse100) / var(R_kse100)` aligned by trading date
5. **Downside Deviation (252D)**: `sqrt(mean(min(R, 0)^2)) * sqrt(252) * 100`
6. **Historical Value at Risk (95% 1D VaR)**: `-quantile(R_252d, 0.05) * 100`
7. **Expected Shortfall / CVaR (95% 1D ES)**: `-mean(R_252d[R_252d <= -VaR_95]) * 100`
8. **Sharpe Ratio (252D)**: `(mean(R) * 252) / (std(R) * sqrt(252))` (annualized excess over 0% benchmark; noted in metadata)
9. **Sortino Ratio (252D)**: `(mean(R) * 252) / downside_deviation_ann`
10. **Liquidity Risk**:
    - `median_turnover_20d_pkr`: 20-session median `Close * Volume`
    - `zero_volume_ratio_60d_pct`: `%` of last 60 sessions with `Volume <= 0`
    - `rel_volume_5d_vs_60d`: `mean(Vol_5d) / mean(Vol_60d)`

---

## 3. Heuristic Risk Score & Classification
- **`heuristic_risk_score` (0–100)**: Explicit weighted composite of 60D annualized volatility, 252D max drawdown severity, 95% Expected Shortfall, 60D market beta, and 60D zero-volume illiquidity ratio.
- **`risk_classification`**:
  - `Low` (`< 30`)
  - `Moderate` (`30–54.9`)
  - `Elevated` (`55–74.9`)
  - `High` (`>= 75`)
  - `Unavailable` (when `< 5` historical sessions are available; `status = "insufficient_data"`)

---

## 4. Verification
Verified in `InvestOPak/tests/test_fyp1_quantitative_engine.py`:
- `test_risk_engine_core_metrics_and_pit`: Confirms `ES >= VaR >= 0`, `MaxDD <= 0`, bounded `[0, 100]` score, and strict `as_of_date` truncation.
- `test_risk_engine_missing_ticker_edge_case`: Confirms graceful `"insufficient_data"` / `"Unavailable"` handling.
