# InvestOPak — FYP1 Final Test Results

**Test Suite:** `InvestOPak/tests/test_fyp1_quantitative_engine.py`  
**Execution Date:** 2026-11-28  
**Result:** **7 passed, 0 failed** (`pytest -v`)

---

## 1. Test Cases & Verified Assertions
1. **`test_risk_engine_core_metrics_and_pit`**:
   - Verified `status == "ok"`, bounded `heuristic_risk_score` (`0–100`), valid `risk_classification`, `max_drawdown_252d_pct <= 0`, `expected_shortfall_95_1d_pct >= var_95_1d_pct >= 0`, positive `vol_60d_ann_pct`, `atr_14`, `natr_14_pct`, and strict `as_of_date="2024-06-28"` point-in-time truncation.
2. **`test_risk_engine_missing_ticker_edge_case`**:
   - Verified `"NONEXISTENT_TICKER_XYZ"` returns `status == "insufficient_data"` and `risk_classification == "Unavailable"`.
3. **`test_sector_context_bank_and_pit`**:
   - Verified `HBL` as of `"2025-06-30"` resolves to Commercial Banks, truncates at `<= 2025-06-30`, and satisfies `stock_return_20d - kse100_return_20d == stock_vs_kse100_excess_pct['20d']`.
4. **`test_unified_conflict_detector_categories_and_guards`**:
   - Verified Categories A, D, E, F trigger appropriately while **bank-aware D/E guard** suppresses `fund_high_leverage_vs_bullish` for `Commercial Banks` and **missing-news guard** suppresses `news_negative_vs_bullish_forecast` when `article_count_7d == 0`.
5. **`test_recommendation_synthesizer_actions_and_abstention`**:
   - Verified `BUY` (bullish + low risk), `SELL` (`is_holding=True` + bearish), `AVOID` (`is_holding=False` + bearish), `ABSTAIN` (severe illiquidity), and `INSUFFICIENT EVIDENCE` (missing forecast).
6. **`test_api_endpoints_live_client`**:
   - Verified `TestClient` `HTTP 200` across `/api/stocks/OGDC/risk`, `/sector-context`, `/conflicts`, and `/recommendation`.
7. **`test_model_hashes_and_10_stock_prediction_parity`**:
   - Verified exact SHA-256 hashes of `candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, and `candidate_20d_tfn.joblib` remain identical to pre-change baseline, and verified exact probability parity (`< 1e-6` tolerance) across all 10 benchmark stocks (`OGDC, PPL, FFC, LUCK, SYS, HBL, UBL, MARI, PSO, SEARL`).
