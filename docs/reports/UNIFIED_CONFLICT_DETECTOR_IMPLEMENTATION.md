# InvestOPak — Unified Rule-Based Conflict Detector Implementation (FYP1 Final)

**Module:** `InvestOPak/backend/conflicts.py` (`detect_multimodal_conflicts` + backward-compatible `detect_conflicts`)  
**Endpoint:** `GET /api/stocks/{ticker}/conflicts?as_of_date=YYYY-MM-DD&horizon=all`

---

## 1. Conflict Categories Implemented (A–F)
1. **Category A — Technical vs Technical**:
   - `tech_rsi_overbought_macd_bearish` (`RSI >= 70` & `MACD hist < 0`)
   - `tech_rsi_oversold_macd_bullish` (`RSI <= 30` & `MACD hist > 0`)
   - `tech_price_above_ema_macd_neg` / `tech_price_below_ema_macd_pos`
2. **Category B — Forecast / Technical vs Fundamental (Bank-Aware)**:
   - `fund_high_pe_vs_bullish_forecast` (`P/E > 30`)
   - `fund_earnings_contraction_vs_bullish` (`YoY EPS < -15%`)
   - `fund_high_leverage_vs_bullish` (`D/E > 2.5` — **automatically skipped** for Commercial Banks / Financial / Insurance sectors!)
   - `fund_deep_value_vs_bearish` (`0 < P/E < 8` with positive ROE)
3. **Category C — Forecast / Technical vs News Sentiment**:
   - `news_negative_vs_bullish_forecast` / `news_positive_vs_bearish_forecast`
   - **Missing-News Safeguard**: When `article_count_7d == 0` or `news_has_article == False`, `data_availability.news_sentiment` is marked `"missing"` and **zero** negative sentiment conflict is emitted.
4. **Category D — Forecast vs KSE-100 HMM Market Regime**:
   - `regime_bearish_vs_bullish_forecast` / `regime_bullish_vs_bearish_forecast`
5. **Category E — Bidirectional Cross-Horizon Disagreement**:
   - `horizon_conflict_5d_vs_10d`, `horizon_conflict_5d_vs_20d`, `horizon_conflict_10d_vs_20d` (symmetric detection regardless of which horizon is bullish vs bearish)
6. **Category F — Forecast Conviction vs Investment Risk / Liquidity**:
   - `risk_high_vs_bullish_conviction` (`max_bullish_confidence >= 0.55` with `Elevated`/`High` risk)
   - `liquidity_thin_vs_bullish_forecast` (`zero_volume_ratio_60d_pct >= 20%`)

---

## 2. Structured Output Schema
Every detected conflict emits:
`rule_id`, `category`, `conflict_type`, `severity`, `horizon`, `explanation`, `evidence`, `source_component`, `data_availability`, and `timestamp`, plus `severity_counts` and per-modality `data_availability` flags.
