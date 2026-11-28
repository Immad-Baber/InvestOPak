# Rule-Based Conflict Detector Audit (`InvestOPak` FYP1 Final)

**Audit Verdict**: **Partially Implemented** (Fragmented across 3 separate files; **no unified production conflict detector** covering all 6 modality pairs).

---

## 1. Conflict Detection Coverage Matrix

| Required Conflict Pair | Classification | Source-Code Evidence | Exact Rules & Thresholds | UI Integration |
| :--- | :---: | :--- | :--- | :--- |
| **1. RSI vs MACD (and EMA vs MACD)** | **Partially Implemented** | `backend/conflicts.py:L30-L53` (`price_vs_ema_vs_macd`); `model_registry.py:L685-L688` | `conflicts.py` checks **Price vs EMA vs MACD** (`last_close > fast_ema and hist < -0.05`). `model_registry.py` checks **RSI vs 5D Forecast** (`rsi_14 > 70 and pred == "Bullish"`). **Direct RSI vs MACD rule** (e.g., `RSI < 30` oversold while `MACD_hist < 0` bearish) is missing. | `conflicts.py` feeds `/api/stocks/{ticker}/analysis` (`stock-details.html`); `model_registry.py` feeds `forecasting-lab.html` (`Signal Tension / Conflict Detected`). |
| **2. Technical vs Fundamental** | **Partially Implemented** *(Prototype only)* | `agents/critic_agent.py:L69-L90` | `critic_agent.py` checks `debt_to_equity > 2.5`, `pe_ratio > 30.0`, `earnings_growth_yoy < -0.15` when evaluating a hypothesis. **NOT wired into active `model_registry.py` or `conflicts.py`!** (e.g., `model_registry.py` does NOT flag Bullish 20D/5D forecast vs Weak Fundamental Health `< 40/100` or negative YoY earnings). | **Not shown** in `forecasting-lab.html` conflict banner. |
| **3. Technical vs News Sentiment** | **Partially Implemented** *(Prototype only)* | `agents/critic_agent.py:L93-L101` (`sentiment_hypothesis_divergence`) | Flags if `hypothesis in ["BULLISH", "UP"]` and `len(neg_news) >= 2`. **NOT wired into active `model_registry.py` or `conflicts.py`!** | **Not shown** in `forecasting-lab.html` conflict banner. |
| **4. Stock Forecasts vs Market Regime** | **Implemented** | `conflicts.py:L120-L138` (`market_vs_stock_regime`); `model_registry.py:L690-L693` | `model_registry.py` flags `Bear Market Drawdown` + 10D `Bullish` (*"counter-trend risk"*) and `Bull Market Expansion` + 10D `Bearish` (*"relative weakness"*). `conflicts.py` compares stock HMM vs KSE-100 HMM. | **Shown** in `forecasting-lab.html` & `stock-details.html`. |
| **5. Different Forecasting Horizons** | **Partially Implemented** | `model_registry.py:L695-L696` | Only checks `5D == "Bearish" and 20D == "Up"`. **Missing** inverse (`5D == "Bullish" and 20D == "Down"`), `5D vs 10D`, and `10D vs 20D` divergences. | **Shown** in `forecasting-lab.html` (only for 5D Bearish / 20D Up). |
| **6. Forecast Confidence vs Investment Risk** | **Missing** | `conflicts.py:L101-L118` only flags ATR `>= 1.4 * mean_atr`; `critic_agent.py` flags liquidity dry-up. | **No rule** checks high-confidence directional forecast (`>= 60%`) paired with High/Extreme Risk (e.g., high VaR/drawdown, liquidity trap, or high ATR). | Missing. |

---

## 2. Architectural Assessment

Currently, conflict logic is **duplicated and disconnected** across:
1. `InvestOPak/backend/conflicts.py` (used by `service.py` / `stock-details.html`)
2. `InvestOPak/backend/model_registry.py:L682-L697` (inline `if` statements used by `forecasting-lab.html`)
3. `InvestOPak/backend/agents/critic_agent.py` (standalone FYP2 prototype not called by Forecasting Lab)

**Recommendation for FYP1 Final**: Consolidate all 6 conflict pairs into a single `detect_multimodal_conflicts(...)` service inside `backend/conflicts.py` returning structured `{rule_id, category, severity, summary, evidence}` objects, and call it from `model_registry.py` and `service.py`.
