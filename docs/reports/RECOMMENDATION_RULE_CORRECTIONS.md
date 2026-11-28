# InvestOPak — Recommendation Synthesizer Rule Corrections (FYP1 Final)

**Module:** `InvestOPak/backend/recommendation_synthesizer.py`  
**Endpoint:** `GET /api/stocks/{ticker}/recommendation?horizon=10d&is_holding=false&risk_tolerance=balanced`

---

## 1. Corrections Applied
1. **Directional Risk Dampening**: High/Elevated risk penalties now **always** reduce directional conviction toward `0` (never making bearish scores more negative).
2. **Neutral-Dominant Guard**: `BUY` is suppressed whenever `Neutral` is the dominant class in 3-class (`5D` / `10D`) models.
3. **Horizon-Specific Confidence Thresholds**: `min_top_prob = 0.54` for binary `20D` vs `0.38` for 3-class `5D`/`10D`.
4. **Explicit Risk Tolerance Profiles**: `conservative` (`+6` BUY threshold, `1.5x` risk dampening, avoids High risk for new capital), `balanced` (default), `aggressive` (`-3` BUY threshold, `0.5x` risk dampening).
5. **Holder vs. Non-Holder Distinction**: `HOLD` is only issued when `is_holding=True`; non-holders (`is_holding=False`) receive `WAIT` in the neutral band and `AVOID` (instead of `SELL`) in the bearish band.
6. **Horizon-Relevant Conflict Filtering**: Only conflicts matching the selected horizon (`h`, `"all"`, or `"short_term"`) apply conviction dampening.
