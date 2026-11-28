# InvestOPak — Risk Engine Numerical Validation (FYP1 Final)

**Module:** `InvestOPak/backend/risk_engine.py`  
**Test Suite:** `InvestOPak/tests/test_fyp1_quantitative_engine.py`

---

## 1. Audited Conventions & Edge-Case Guards
1. **Return Convention**: Simple daily returns `close.pct_change()` for drawdown, VaR, ES, Sharpe, Sortino, and KSE-100 market beta alignment; log returns `ln(C_t / C_{t-1})` for 20D/60D/252D annualized volatility (`std(ddof=1) * sqrt(252) * 100`).
2. **VaR & Expected Shortfall Units**: Positive loss-magnitude percentages (e.g., `2.96%` 95% 1D VaR, `4.11%` 95% 1D ES for `OGDC`), with `ES >= VaR >= 0`.
3. **Sharpe & Sortino**: Annualized (`* 252` mean / `* sqrt(252)` std or downside deviation) using `0.0%` excess return baseline.
4. **Lookback Minimums**:
   - `< 5` sessions -> `status = "insufficient_data"`, `risk_classification = "Unavailable"`, `heuristic_risk_score = None`.
   - `5–19` sessions -> `risk_classification = "Unavailable"`, `heuristic_risk_score = None` (prevents misleading `"Moderate (50.0)"` score when all volatility/drawdown/tail metrics are `None`).
   - `>= 20` sessions -> 20D vol, 20D turnover, 60D zero-volume ratio.
   - `>= 30` aligned sessions -> 60D market beta vs KSE-100.
   - `>= 60` sessions -> 252D downside deviation, 95% VaR, 95% ES, Sharpe, Sortino.
5. **Heuristic Composite Score**: Explicitly labeled `is_heuristic_score = True` (`0.30*Vol + 0.25*DD + 0.25*ES + 0.20*Liquidity`).

---

## 2. Manual Synthetic Numerical Reference Verification
Verified in `test_risk_engine_manual_numerical_reference`:
- 60 alternating `+1%` / `-1%` daily returns -> exact sample `std(ddof=1) * sqrt(252) * 100 = 16.008%` and exact 95% 1D VaR = `1.00%`.
