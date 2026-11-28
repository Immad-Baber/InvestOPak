# Recommendation Synthesizer Audit (`InvestOPak` FYP1 Final)

**Audit Verdict**: **Missing in Active Production UI** / **Prototype-Only in `agents/orchestrator.py`** (`recommender.py` recommends *indicators*, NOT *BUY/HOLD/SELL* stock actions).

---

## 1. Prediction vs. Investment Decision-Making in the Current Codebase

| Module | Source File & Lines | What It Actually Outputs | Is It BUY / HOLD / SELL? |
| :--- | :--- | :--- | :---: |
| **Candidate Forecasting Lab** | `InvestOPak/backend/model_registry.py:L510-L605` | Calibrated class probabilities (`Bearish/Neutral/Bullish` for 5D/10D; `Down/Up` for 20D) | **No** — Pure prediction probabilities |
| **Indicator Recommender** | `InvestOPak/backend/recommender.py:L136-L236` (`recommend`) | List of **technical indicators to draw** (`ema`, `macd`, `adx`, `rsi`, `bb`, `obv`, `atr`) + indicators to avoid based on HMM regime & user risk preference | **No** — UI chart indicator selector, NOT a trade decision |
| **Shadow Decision Ranking** | `InvestOPak/backend/production_decision/service.py:L65-L190` | Cross-sectional ranking `score = P(Bullish) - P(Bearish)`, Top/Bottom Quintile (`Q5` vs `Q1`), and selective confidence filter (`tau = 0.40`) | **Partial** — Relative ranking score, not a synthesized multi-modal `BUY/HOLD/SELL` |
| **FYP2 Orchestrator Prototype** | `InvestOPak/backend/agents/orchestrator.py:L270-L316` | `STRONG_BUY`, `ACCUMULATE`, `HOLD`, `REDUCE`, `AVOID` using `synthesized_score = (0.45 * model_conf + 0.30 * rag_win_rate) * critic_score` | **Prototype Only** — Not wired into `forecasting-lab.html` or `stock-details.html`, and lacks Risk Score / Horizon weighting |

---

## 2. How Probabilities, Horizon, Fundamentals, Regime, Risk & Conflicts Currently Interact

- In `model_registry.py` (`/api/v2/forecasting-lab/analysis`), all 6 signals are returned **side by side** as separate JSON blocks (`forecasts`, `explainability.technical_indicators`, `hmm_regime`, `news_sentiment`, `point_in_time_fundamentals`, `conflicting_signals`), leaving the user to mentally synthesize them into a decision.
- In `agents/orchestrator.py:L276-L303`, a prototype synthesis formula exists, but:
  1. It only looks at **one** horizon at a time instead of reconciling 5D/10D/20D.
  2. It has **no Risk Module input** (VaR, Drawdown, Liquidity Risk).
  3. It has **no Fundamental Health gating** (e.g., blocking `STRONG_BUY` when `fundamental_score < 40` or negative equity).
  4. It is **not** exposed on the Forecasting Lab UI.

---

## 3. Recommended Deterministic Synthesis Methodology for FYP1 Final

Without needing any LLM, build a transparent, deterministic `backend/recommendation_synthesizer.py` that maps the quantitative outputs into **`BUY` / `HOLD` / `SELL`** (with `STRONG_BUY`, `BUY`, `HOLD`, `SELL`, `AVOID` or clean 3-tier `BUY / HOLD / SELL` + conviction level):
1. **Horizon-Weighted Directional Edge**: Combine calibrated net directional edge `(P(Bull) - P(Bear))` weighted by user horizon (`Short: 5D/10D`, `Medium: 10D/20D`, `Long: 20D + Fundamentals`).
2. **Fundamental & Regime Modifiers**: Penalize/boost conviction using `fundamental_score` (0–100) and `KSE-100 HMM` alignment.
3. **Risk & Conflict Gating (Hard Guardrails)**:
   - Downgrade `BUY → HOLD` if `Risk Tier == High/Extreme` or `>= 2` severe conflicts exist.
   - Downgrade `BUY → HOLD` if `confidence < tau` (low calibrated edge).
4. **Structured Output**: `{action: "BUY"|"HOLD"|"SELL", conviction: "High"|"Moderate"|"Low", score_0_100, drivers: [...], guardrails_triggered: [...]}`.
