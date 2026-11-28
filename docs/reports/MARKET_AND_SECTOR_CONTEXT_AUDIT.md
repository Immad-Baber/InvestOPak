# Market and Sector Context Module Audit (`InvestOPak` FYP1 Final)

**Audit Verdict**: **Partially Implemented** (Market regime via HMM and stock-level market features are implemented; **Sector Performance/Momentum, Stock-Market Correlation display, Inter-Stock Relationships, and Cross-Sectional Ranks in production are MISSING / Research-Only**).

---

## 1. Capability Inventory

| Capability | Classification | Source-Code Evidence | Production Integration Status |
| :--- | :---: | :--- | :--- |
| **KSE-100 Market Trend** | **Implemented** | `InvestOPak/backend/regime.py` (`detect("KSE100")`); `main.py:L275` (`/api/market/regime`); `stage4_features.py:L48-L50` (`mkt_kse100_ret_5d/20d/60d`, `mkt_kse100_dist_sma50_pct`, `mkt_kse100_dist_sma200_pct`) | **Integrated**: `/api/market/regime` serves live KSE-100 trend/regime to `dashboard.html` and `market-overview.html`; KSE-100 features are inside `candidate_*.joblib`. *(Note: `market_index_kse100_v2.parquet` ends 2026-10-13 while `stocks/KSE100.csv` is current.)* |
| **Stock vs Market Relative Strength** | **Implemented** *(ML Feature)* / **Missing** *(UI Card)* | `stage4_features.py:L50` (`rel_ret_20d_vs_kse100`, `rel_ret_60d_vs_kse100` in `track_a_technical_panel.parquet` and `candidate_*.joblib`) | Used inside 5D/10D/20D ML predictions; **not surfaced** as an explicit Relative Strength metric in `/api/v2/forecasting-lab/analysis` explainability. |
| **Rolling Market Beta** | **Implemented** *(ML Feature)* / **Missing** *(UI Card)* | `stage4_features.py:L50` (`rolling_beta_60d` in `track_a_technical_panel.parquet` and `candidate_*.joblib`) | Used inside ML models; **not surfaced** in live UI/risk cards. |
| **Stock-Market Correlation** | **Missing** | None in `InvestOPak/backend/` or `stage4_features.py` (only `rolling_beta_60d`, not Pearson/Spearman correlation $\rho$) | Missing. |
| **Sector Performance & Sector Momentum** | **Missing** *(in Quantitative Engine)* | Static ticker-to-sector mapping exists in `backend/data/stock_sectors.json` and `backend/news.py:L76-L111` (`SECTOR_MAP`); `InvestOPak/news data/sentiment_results/sector_sentiment_daily.parquet` tracks **news** sector sentiment only. | **Missing** price-return sector indices, equal-weighted sector 5D/20D momentum, and stock-vs-sector alpha. |
| **Inter-Stock Relationships** | **Missing** | None (no pair correlation matrix, sector peer clustering, or graph/spillover features in active backend) | Missing (only cross-sectional rankings in `production_decision` compare scores across stocks). |
| **Cross-Sectional Percentile Ranks** | **Research-Only** | `independent_forecasting_v2` / `investopak_fusion_research` 60-feature matrix (`cs_rank_ret_5d`, `cs_rank_ret_20d`, `cs_rank_ret_60d`, `cs_rank_vol_20d`, `cs_rank_rel_vol_20d`, `cs_rank_dist_sma_50_pct`, `cs_rank_dist_sma_200_pct`, `cs_rank_rsi_14`) | **Intentionally omitted** from `candidate_*.joblib` (52 tech features) so single-ticker inference does not require loading all 140+ stocks daily. `production_decision/service.py` does cross-sectional *prediction* ranking (`P(Bull) - P(Bear)`), not technical feature ranking. |

---

## 2. HMM Market Regime vs. Broader Market & Sector Context

- **HMM Market Regime (`InvestOPak/backend/regime.py`)**: Fits a 5-seed 3-state Gaussian HMM (`Bullish`, `Sideways`, `Bearish`) on KSE-100 log returns and 20D realized volatility. It answers *"What macro state is the index in?"*
- **Broader Market & Sector Context (Gap)**: Does **not** answer *"Is this stock outperforming its sector peers (e.g., OGDC vs Oil & Gas Exploration index)? Is Oil & Gas rotating into leadership while Banking lags? What is the stock's 60D correlation and beta to KSE-100?"*
- **Recommendation for FYP1 Final**: Add a lightweight `sector_context.py` helper using `stock_sectors.json` + `stocks/*.csv` to compute 5D/20D sector average return, stock-vs-sector excess return, 60D KSE-100 correlation, and 60D rolling beta for explainability without retraining ML models.
