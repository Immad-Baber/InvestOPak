# InvestOPak — FYP1 Final Quantitative API Documentation

**Base URL:** `http://localhost:8000`  
**Backend Entry:** `InvestOPak/backend/main.py`

---

## 1. New FYP1 Final Quantitative Endpoints

### `GET /api/stocks/{ticker}/risk`
- **Query Params:** `as_of_date` (optional, `YYYY-MM-DD`)
- **Source:** `backend/risk_engine.py -> compute_risk_metrics`
- **Returns:** `status` (`"ok"` | `"insufficient_data"`), `ticker`, `analysis_date`, `risk_classification` (`Low` | `Moderate` | `Elevated` | `High` | `Unavailable`), `heuristic_risk_score` (`0–100`), `metrics` (`vol_20d_ann_pct`, `vol_60d_ann_pct`, `vol_252d_ann_pct`, `atr_14`, `natr_14_pct`, `max_drawdown_252d_pct`, `market_beta_60d`, `downside_deviation_252d_pct`, `var_95_1d_pct`, `expected_shortfall_95_1d_pct`, `sharpe_252d`, `sortino_252d`, `median_turnover_20d_pkr`, `zero_volume_ratio_60d_pct`, `rel_volume_5d_vs_60d`), `data_coverage`, `explanations`.

### `GET /api/stocks/{ticker}/sector-context`
- **Query Params:** `as_of_date` (optional, `YYYY-MM-DD`)
- **Source:** `backend/sector_context.py -> compute_sector_context`
- **Returns:** `status`, `ticker`, `sector`, `analysis_date`, `stock_returns_pct`, `kse100_returns_pct`, `stock_vs_kse100_excess_pct`, `stock_kse100_corr_60d`, `stock_kse100_beta_60d`, `sector_returns_pct`, `stock_vs_sector_excess_pct`, `sector_vs_kse100_rs_20d_pct`, `sector_rank_20d`, `total_sectors_ranked`, `sector_breadth_positive_20d_pct`, `peer_stocks`, `limitations`.

### `GET /api/stocks/{ticker}/conflicts`
- **Query Params:** `as_of_date` (optional), `horizon` (`all` | `5` | `10` | `20`)
- **Source:** `backend/conflicts.py -> detect_multimodal_conflicts`
- **Returns:** `ticker`, `as_of_date`, `conflicts[]` (`rule_id`, `category`, `conflict_type`, `severity`, `horizon`, `explanation`, `evidence`, `source_component`, `data_availability`, `timestamp`), `total_count`, `severity_counts`, `data_availability`.

### `GET /api/stocks/{ticker}/recommendation`
- **Query Params:** `as_of_date` (optional), `horizon` (`5d` | `10d` | `20d`), `is_holding` (`true` | `false`)
- **Source:** `backend/recommendation_synthesizer.py -> synthesize_recommendation`
- **Returns:** `ticker`, `as_of_date`, `horizon`, `horizon_target_definition`, `is_holding`, `action` (`BUY` | `HOLD` | `SELL` | `AVOID` | `ABSTAIN` | `INSUFFICIENT EVIDENCE`), `conviction`, `composite_score`, `guardrails_triggered[]`, `reasoning[]`, `methodology_note`.

---

## 2. Extended Forecasting Lab Endpoint
`GET /api/forecasting-lab/analyze?ticker={ticker}&as_of_date={date}&horizon={all|5|10|20}` preserves all existing `forecasts` and `explainability` fields while embedding `risk_assessment`, `sector_context`, `unified_conflicts`, and `recommendation`.
