# 06 — Complete Technical Implementation

## 1. End-to-End Data Flow
1. **Data Collection & Cleaning (`data_loader.py`, `live_market.py`, `module 0/`):** Loads `508` eligible PSX CSVs (`>= 252` bars), applies `pypsx`/`psxdata` live quotes, and reads `fundamentals_pit_v2.parquet` + `live_news_cache.json`.
2. **Feature Engineering (`indicators.py`, `dataset_builder.py`, `sector_context.py`):** Computes causal technical indicators, KSE-100 market/regime proxies, sector context, and PIT fundamental/news features.
3. **Quantitative Engines:**
   - `regime.py`: `detect(..., asof=cutoff)` fits 3-state `GaussianHMM` on truncated KSE-100 history (`Bullish`, `Sideways`, `Bearish`).
   - `ga.py`: Genetic Algorithm optimizes indicator/strategy parameters per ticker.
   - `risk_engine.py`: Computes heuristic risk score (`0–100`), liquidity gates (`zero_volume_ratio_60d >= 0.35`), and volatility classification (`Low`, `Moderate`, `Elevated`, `High`).
   - `conflicts.py`: `detect_conflicts()` (technical divergences) + `detect_multimodal_conflicts()` (6 categories: Tech-vs-Tech, Tech-vs-Fund [bank-aware], Tech-vs-News, Stock-vs-KSE100, Cross-Horizon, Conviction-vs-Risk).
4. **ML Forecasting & Explainability (`model_registry.py`, `ml_engine.py`, `explainability_engine.py`):** Loads `StrictTrainPreprocessor` + `HistGradientBoostingClassifier` + `temperature` scaling; computes SHAP explanations (`/api/ml/explain/{ticker}`).
5. **Decision Synthesis (`recommendation_synthesizer.py`):** Combines calibrated probabilities, risk dampening, liquidity abstention, and conflict penalties (`8.0` per high, `4.0` per warning, max `20.0`) into `BUY`, `HOLD`, `WAIT`, `SELL`, `AVOID`, or `ABSTAIN`.

## 2. Current Limitations
- Historical split/ex-dividend adjustment factors are unavailable (`72` single-day jumps `>50%` across `1.169M` bars).
- Production 20D continuous regressor (`MAE 12.14%`, `RMSE 23.55%`) is diagnostic-only and does not beat constant zero.
- `module 2` news corpus is `99.4%` headline-only prior to FYP-2 ingestion.
