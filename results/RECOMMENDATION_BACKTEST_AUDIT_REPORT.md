# Recommendation Synthesizer Backtest Verification Audit (2025–2026)

**Audit Scope & Integrity Policy:**  
This audit verifies the out-of-sample (OOS) backtest of the frozen InvestOPak Recommendation Synthesizer (`results/scripts/backtest_recommendation_synthesizer.py`) across `4,292` non-overlapping 10-trading-day rebalance observations (`45` rebalance dates, `100` liquid PSX equities, January 2025 – October 2026). **Zero production files were modified**, and **zero thresholds, models, or decision rules were tuned or optimized**.

---

## 1. Contextual Module Execution Audit

Each historical decision passed through the actual production decision engine (`InvestOPak/backend/recommendation_synthesizer.py`), with contextual inputs categorized strictly as **Directly Executed**, **Causally Proxied**, or **Omitted**:

| Module | Status in Backtest | Implementation Details |
| :--- | :--- | :--- |
| **Technical-Only ML Forecasts (5D & 10D)** | **Directly Executed** | Loaded frozen artifacts `candidate_5d_t.joblib` and `candidate_10d_t.joblib` (trained `<= 2023`, calibrated `2024`). |
| **Multimodal Conflict Detection** | **Directly Executed** | Called production `conflicts.detect_multimodal_conflicts()` with `horizon="10d"`. |
| **Recommendation Synthesizer** | **Directly Executed** | Called production `recommendation_synthesizer.synthesize_recommendation()` (`risk_tolerance="Moderate"`, `is_holding=False`). |
| **Gaussian HMM Regime Detection** | **Causally Proxied** | Did **not** execute `backend.regime.detect()` (5-seed Gaussian HMM + stacker). Used a causal 20-session KSE-100 index return threshold (`mom20 > +2%` → Bull, `< -2%` → Bear, else Sideways). |
| **Risk Engine** | **Causally Proxied** | Did **not** execute `backend.risk_engine.compute_risk_metrics()` (no beta, VaR, or Sharpe). Used a causal volatility/drawdown heuristic (`0.7 * vol_60d + 0.5 * |dd_252_pct|`) paired with true historical `zero_volume_ratio_60d_pct` and `median_turnover_20d_pkr` from the feature dataset. |
| **Sector Context** | **Proxied (Static)** | Passed static ticker-to-sector mapping (`{"sector": sector}`) without live sector excess return or breadth rank (`backend.sector_context.compute_sector_context()`). |
| **Fundamental Analysis** | **Omitted** | Passed empty `fundamentals={}` (no historical point-in-time financial statement archive available). |
| **News Intelligence** | **Omitted** | Passed empty `news_snapshot={}` (no historical point-in-time news sentiment archive available). |

**Defense Implication:** The backtest evaluates the **technical-ML + risk/liquidity guardrail + regime-proxy + conflict-detection** slice of the synthesizer. Fundamental and news overrides are not evaluated historically and are explicitly disclosed as omitted due to lack of point-in-time historical archives.

---

## 2. Point-in-Time (PIT) Availability & Zero-Lookahead Verification

Every input supplied at decision date $t$ was verified for strict causality:
1. **Frozen Models:** `candidate_5d_t.joblib` and `candidate_10d_t.joblib` were frozen prior to 2025 (`<= 2023` training, `2024` calibration).
2. **Causal Features & Proxies:** All stock features, `zero_volume_ratio_60d_pct`, `median_turnover_20d_pkr`, rolling 60D volatility, 252D drawdown, and 20D KSE-100 momentum were computed strictly using data available up to `trading_date` $t$.
3. **Strict Forward Evaluation Window:** Verified across all `4,292` observations that `end_10d > trading_date` (`all_end_10d_strictly_after_decision = true`), and rebalance dates are spaced at non-overlapping 10-session intervals ending before the October 15, 2026 data cutoff.

---

## 3. Complete Synthesizer vs. Forecast-Only Baseline (Identical `4,292` Observations)

To isolate the incremental value of the synthesizer's risk, regime, and conflict layers over raw forecast probabilities alone, we evaluated a **Forecast-Only Baseline** on the exact same `4,292` observations (`BUY` if `P(Bullish) - P(Bearish) >= 0.08` and `Bullish` dominant; `AVOID` if `<= -0.08` and `Bearish` dominant; else `WAIT`).

| Decision | Synthesizer Count (Cov %) | Synthesizer Mean 10D Ret | Synthesizer Win / Loss-Avoid Rate | Forecast-Only Count (Cov %) | Forecast-Only Mean 10D Ret | Forecast-Only Win / Loss-Avoid Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BUY** | `636` (`14.82%`) | `+1.327%` | **55.03%** (`ret > 0`) | `989` (`23.04%`) | `+1.364%` | `53.39%` (`ret > 0`) |
| **WAIT** | `2,761` (`64.33%`) | `+0.639%` | `39.12%` (`|ret| <= 2.5%`) | `2,323` (`54.12%`) | `+0.453%` | `38.61%` (`|ret| <= 2.5%`) |
| **AVOID** | `895` (`20.85%`) | `-0.605%` | **60.11%** (`ret < 0`) | `980` (`22.83%`) | `-0.342%` | `59.39%` (`ret < 0`) |
| **ABSTAIN** | `0` (`0.00%`) | — | — | `0` (`0.00%`) | — | — |
| **BUY − AVOID Spread** | — | **+1.932%** | — | — | `+1.706%` | — |

**Key Takeaways:**
- **Higher Directional Precision:** The complete synthesizer improved `BUY` directional win rate (`55.03%` vs. `53.39%`, `+1.64 pp`) and `AVOID` loss-avoidance rate (`60.11%` vs. `59.39%`, `+0.72 pp`).
- **Stronger Risk Filtering & Separation:** `AVOID` calls under the full synthesizer averaged `-0.605%` vs. `-0.342%` for forecast-only, widening the `BUY − AVOID` 10-day return spread from `+1.706%` to **+1.932%** (`+0.226 pp`).
- **Selectivity:** The synthesizer narrowed `BUY` coverage from `23.04%` to `14.82%`, routing riskier or conflicting borderline setups into `WAIT` (`64.33%` vs. `54.12%`).

---

## 4. Zero-`ABSTAIN` Explanation & Guardrail Exercise Verification

Across all `4,292` backtest rows, `ABSTAIN` (`count = 0`) never fired for two structural, data-verified reasons:
1. **Liquid 100-Stock Universe:** In `recommendation_synthesizer.py`, the liquidity abstention gates require `zero_volume_ratio_60d_pct >= 35%` (`0.35`) or `median_turnover_20d_pkr <= 0.0`. Across the 100-equity PSX liquid panel, the observed worst-case values were:
   - `max(zero_volume_ratio_60d) = 0.0167` (`1.67%`, well below the `35%` threshold; `count_zv_ge_035 = 0`)
   - `min(median_turnover_20d_pkr) = 7,350.32 PKR` (strictly above `0.0`; `count_turn_le_0 = 0`)
2. **Near-Tie Ambiguity Gate Inactive Without News/Fundamentals:** The ambiguity gate (`prob_margin < 0.05` AND `(n_high + n_warn) >= 2` AND `|score| < 6.0`) requires at least two horizon-relevant `high`/`warning` conflicts. With `fundamentals={}` and `news_snapshot={}` omitted, zero observations satisfied both `prob_margin < 0.05` and `>= 2` conflicts (`count_ambiguity_gate = 0`).

**Guardrail Unit Verification:** Direct calls to `recommendation_synthesizer.synthesize_recommendation()` confirmed all three abstention paths execute correctly when triggered:
- `zero_volume_ratio_60d_pct = 40.0` → **`ABSTAIN`**
- `median_turnover_20d_pkr = 0.0` → **`ABSTAIN`**
- `prob_margin = 0.0` (`Bearish=0.35, Neutral=0.30, Bullish=0.35`) with 2 conflicts (`severity="high"`, `severity="warning"`, `horizon="10d"`) → **`ABSTAIN`**

---

## 5. Overall & Yearly Baseline Mean Return Reconciliation

Reconciling the unconditional 10-day forward return across all `4,292` observations against the two calendar-year subsets:
- **2025 (`n = 2,431`):** Mean 10D return = `+1.353563%`
- **2026 (`n = 1,861`):** Mean 10D return = `-0.657695%`
- **Combined (`n = 4,292`):** Unconditional mean 10D return = `+0.481486%`
- **Weighted Check:** `(2431 * 1.353563 + 1861 * (-0.657695)) / 4292 = +0.481486%` (**exact match, `diff = 0.0`**).

---

## 6. Date-Clustered 95% Confidence Intervals (`45` Rebalance Dates, `B = 2,000`)

Because stocks observed on the same rebalance date share common market shocks, standard i.i.d. binomial/t confidence intervals understate uncertainty. We computed **date-clustered bootstrap 95% confidence intervals** (`B = 2,000` resamples with replacement over the `45` rebalance dates):

| Metric | Point Estimate | 95% Date-Clustered Bootstrap CI |
| :--- | :---: | :---: |
| **BUY Win Rate (`ret > 0`)** | `55.03%` | **[42.50%, 68.25%]** |
| **AVOID Loss-Avoidance Rate (`ret < 0`)** | `60.11%` | **[49.89%, 70.96%]** |
| **BUY − AVOID 10D Return Spread** | `+1.932%` | **[-1.270%, +5.716%]** |

**Statistical Interpretation:** Across `45` non-overlapping rebalance clusters in 2025–2026, the point estimates favor the synthesizer (`+1.932%` spread, `55.03%` BUY win rate, `60.11%` AVOID loss-avoidance rate), **but the date-clustered 95% CI on the BUY − AVOID spread (`[-1.270%, +5.716%]`) spans zero**. Consequently, we report this backtest as **promising directional and risk-filtering evidence** rather than claiming statistically significant alpha at $\alpha = 0.05$.

---

## Artifacts
- Audit script: `results/scripts/audit_recommendation_backtest.py`
- Audit JSON output: `results/recommendation_backtest_audit.json`
- Backtest script: `results/scripts/backtest_recommendation_synthesizer.py`
- Backtest summary: `results/RECOMMENDATION_SYNTHESIZER_BACKTEST_2025_2026.md`
