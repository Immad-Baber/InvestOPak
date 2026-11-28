# InvestOPak — Deterministic Recommendation Synthesizer Methodology (FYP1 Final)

**Module:** `InvestOPak/backend/recommendation_synthesizer.py`  
**Endpoint:** `GET /api/stocks/{ticker}/recommendation?as_of_date=YYYY-MM-DD&horizon=10d&is_holding=false`

---

## 1. Prediction vs. Investment Decision-Making
Forecasting models (`5D`, `10D`, `20D`) output **calibrated class probabilities** over their native target definitions:
- **5D**: 3-class (`Bullish > +2.0%`, `Neutral [-2.0%, +2.0%]`, `Bearish < -2.0%`)
- **10D**: 3-class (`Bullish > +2.5%`, `Neutral [-2.5%, +2.5%]`, `Bearish < -2.5%`)
- **20D**: 2-class (`Up > 0.0%`, `Down/Flat <= 0.0%`)

`synthesize_recommendation(...)` separates **probability prediction** from **actionable investment decision-making** (`BUY`, `HOLD`, `SELL`, `AVOID`, `ABSTAIN`, `INSUFFICIENT EVIDENCE`) by applying explicit heuristic risk and conflict guardrails.

---

## 2. Heuristic Decision Guardrails
1. **Data Sufficiency Gate (`INSUFFICIENT EVIDENCE`)**: Triggered if the target horizon forecast is unavailable or `risk_assessment.status == "insufficient_data"`.
2. **Severe Illiquidity Gate (`ABSTAIN`)**: Triggered if `zero_volume_ratio_60d_pct >= 35%` or `median_turnover_20d_pkr <= 0`.
3. **Composite Risk-Adjusted Score (`[-100, +100]`)**:
   - Base score = `(P_bull - P_bear) * 100`
   - Risk penalty: `-12` pts for `High` risk (`>= 75`), `-6` pts for `Elevated` risk (`>= 55`)
   - Conflict dampening: up to `20` pts toward `0` (`8` pts per `high` conflict, `4` pts per `warning` conflict)
   - Mild sector confirmation: `±3` pts if 20D excess return vs KSE-100 exceeds `±3%` in the same direction
4. **Ambiguity Gate (`ABSTAIN`)**: Triggered when top-2 probability margin `< 5%` with `>= 2` high/warning conflicts and `|score| < 6`.
5. **Action Mapping**:
   - `BUY`: `score >= 8` (or `>= 12` under `Elevated/High` risk), `P_bull > P_bear`, `max_prob >= 0.38`
   - `SELL` (when `is_holding=True`) or `AVOID` (when `is_holding=False`): `score <= -8` and `P_bear > P_bull`
   - `HOLD`: otherwise
