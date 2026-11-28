# InvestOPak — FYP1 Final Completion Roadmap

Covers **Sections 5, 6, 7 & 8** of the Quantitative Engine Audit: Genetic Algorithm verification, Forecasting Engine discrepancy verification, Future Agent Readiness, and the prioritized FYP1 Final completion plan.

---

## 1. Genetic Algorithm (GA) Verification (Section 5)

- **Classification**: **Implemented (Offline / Background)** — `InvestOPak/backend/ga.py` (203 lines) & `InvestOPak/backend/ga_worker.py` (225 lines).
- **Current Connection to Engine**:
  - `backend/service.py:L116-L122` checks `docs/ga_results/{ticker}.json` via `_load_ga_genome(ticker)`. If a pre-computed GA genome JSON exists on disk, it overrides `recommender.preset_for(goal)` for chart indicator overlays (`rsi`, `macd`, `bb`, `ema`, `adx`, `atr`, `stoch`).
  - `backend/main.py:L555-L580` exposes `POST /api/optimization/run` and `GET /api/optimization/run/{run_id}` (PostgreSQL-backed async worker).
  - **Crucial Boundary**: GA is **NOT** connected to `candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, or `candidate_20d_tfn.joblib` (those ML models use fixed 52-feature schemas).
- **Objective Function (`ga.py:L138-L142`)**:
  `fitness = median(sharpe) - 1.5 * median(|max_drawdown|) - 0.002 * total_trades - max(0, 0.05 - mean_exposure) * 2`
  Evaluated across 3 chronological folds inside the 70% training segment (30% chronological holdout untouched).
- **Optimized Parameters (`ga.py:L14-L23`)**: 15 integer indicator parameters (`rsi_period`, `rsi_lower/upper`, `macd_fast/slow/signal`, `ema_fast/slow`, `bb_period/std`, `adx_period/min`, `atr_period`, `stoch_period/signal`) + 8 binary inclusion bits (`use_rsi`..`use_stoch`).
- **Recommendation**: **Keep GA strictly as an offline/async optimization component** (never run GA inside synchronous inference). Keep `_load_ga_genome()` for chart overlays only.

---

## 2. Forecasting Engine Verification & Discrepancies (Section 6)

Verified directly against `investopak_fusion_research/train_and_serialize_candidate_models.py` and `InvestOPak/backend/model_registry.py`:

| Check / Discrepancy | Verified Source-Code Finding | Status |
| :--- | :--- | :---: |
| **1. Feature Schemas & Fusion** | `candidate_5d_tn.joblib`: **63** (52 tech + 11 news). `candidate_10d_tnh.joblib`: **66** (52 tech + 11 news + 3 HMM proxy). `candidate_20d_tfn.joblib`: **75** (52 tech + 12 fundamental + 11 news). Estimator: `HistGradientBoostingClassifier`. | **Verified** |
| **2. 52 vs 60 Technical Features** | `candidate_*.joblib` uses **52** single-stock + KSE-100 features (`mkt_kse100_*`, `rel_ret_*`, `rolling_beta_60d`, `mkt_breadth_above_sma50`). The **8 extra features** in the 60-feature research matrix are daily cross-sectional percentile ranks (`cs_rank_*`), omitted in production for <15ms single-ticker inference. | **Verified** |
| **3. Forward-Return Leakage Check** | **Important Finding in `train_and_serialize_candidate_models.py:L138-L149, L176-L187, L214-L225`**: Training uses `yr <= 2024`, and **temperature calibration (`fit_temperature`) fits on `yr == 2024`**, which is *inside* `yr <= 2024` (in-sample temperature fit)! Meanwhile, `run_final_multi_horizon_audit.py` and `independent_forecasting_v2` used strictly purged out-of-sample inner splits. `2025–2026` evaluation remains out-of-sample relative to `yr <= 2024`. | **Verified Caveat** *(Document for FYP1; do not retrain now)* |
| **4. 5D Target Threshold** | `train_and_serialize_candidate_models.py:L135` trains 5D on **`±2.0%`** (`r5 > 2.0`, `r5 < -2.0`), and `model_registry.py:L556,L595` evaluates `±2.0%`. Older README/docs erroneously wrote `±1.5%`. **Ground truth in code = `±2.0%`.** | **Verified** |
| **5. Conflicting Accuracy Results** | Holdout (`STATISTICAL_TESTS_AND_CIS.json`, 4.1k–4.3k rows): 5D `42.20%`, 10D `39.64%`, 20D `56.04%`. Expanding Walk-Forward (`EXPANDING_WALK_FORWARD_RESULTS.csv`, 135,951 rows): 5D $T+N$ `43.86%`, 10D $T+N+H$ `42.42%` (CI up to `42.58%`), 20D $T+F+N$ `55.83%`. Different sample sizes, target thresholds, and 52 vs 60 feature sets explain the differences. | **Verified** |
| **6. Sparse Company-Specific News** | `track_c_news_panel.parquet` (229,876 rows) has `news_comp_count_7d > 0` on only **1.40%** of all rows (**1.83%** in 2021–2026). Market-wide news sentiment covers all days, while company-specific coverage is sparse. | **Verified** |
| **7. Latest FinBERT Pipeline Integration** | **Not yet integrated into ML feature vector**: `fdc8b24` added `stacked_calibrator_v1.joblib` + `fetch_daily_news.py` inside `module 2 news sentiment analysis/` and improved `backend/news.py` + `js/news.js` for the **News UI**. However, `candidate_*.joblib` inference in `model_registry.py` still reads static `track_c_news_panel.parquet` (which stops at `2026-11-16`). | **Verified Gap** |
| **8. HMM Proxy in 10D Candidate** | `train_and_serialize_candidate_models.py:L95-L103` builds `hmm_regime_bull/bear/sideways` via a deterministic `±2%` KSE-100 20D momentum threshold, whereas `backend/regime.py` fits a real 5-seed Gaussian HMM. | **Verified Caveat** |

---

## 3. Future Agent Readiness (Section 7 — Audit Only, No Implementation)

| Future Agent | Existing Prototypes / Endpoints | Readiness | Missing Structured Interfaces / Tools |
| :--- | :--- | :---: | :--- |
| **Agent 1: LLM Investment Consultant** | `agents/orchestrator.py` (prototype), `/api/v2/forecasting-lab/analysis`, `/api/stocks/{ticker}/fundamental`, `/api/market/regime` | **Partial** | Missing `/api/stocks/{ticker}/risk`, unified `/api/stocks/{ticker}/conflicts`, `/api/stocks/{ticker}/sector-context`, and deterministic `/api/stocks/{ticker}/recommendation` (`BUY/HOLD/SELL`). |
| **Agent 2: Evidence & Similar Cases RAG** | `agents/rag_agent.py` (TF-IDF over 40,430 `master_news_corpus.parquet` articles) | **Partial** | `master_news_corpus` news retrieval exists; **missing** vector embeddings (`pgvector`), corporate filing/report chunk retrieval, and historical quantitative analog case search (matching past technical+regime+news states and returning $T+5/10/20$ outcome distributions). |
| **Agent 3: Disconfirmation Agent** | `agents/critic_agent.py` + `backend/conflicts.py` | **Partial** | Currently rule-based only; missing structured input from Risk Engine, unified Conflict Detector, and historical analog failure-rate tool from Agent 2. |

---

## 4. What Is Genuinely Missing & Prioritized FYP1 Final Completion Roadmap (Section 8)

### Must-Complete Before FYP1 Final (Without Retraining ML Models)
1. **Build Dedicated Investment Risk Module (`backend/risk_engine.py` + `GET /api/stocks/{ticker}/risk`)** — *Priority 1 (Critical)*:
   - Compute 252D Historical VaR (95%), Expected Shortfall (CVaR), Max Drawdown, Downside Deviation, Sharpe, Sortino, 60D Rolling Beta vs KSE-100, Liquidity Score, and 0–100 Risk Score/Tier from existing `stocks/*.csv`.
2. **Add Market & Sector Context Endpoint (`backend/sector_context.py` + `GET /api/stocks/{ticker}/sector-context`)** — *Priority 2 (High)*:
   - Compute 60D Stock-KSE100 correlation, rolling beta, equal-weighted Sector 5D/20D return/momentum using `stock_sectors.json`, and stock-vs-sector excess return.
3. **Unify Rule-Based Conflict Detector (`backend/conflicts.py`)** — *Priority 3 (High)*:
   - Merge `conflicts.py`, `model_registry.py`, and `critic_agent.py` rules into one unified detector covering all 6 pairs (including RSI vs MACD, Tech vs Fundamental, Tech vs News, Confidence vs Risk, and all Horizon pairs).
4. **Build Deterministic Recommendation Synthesizer (`backend/recommendation_synthesizer.py`)** — *Priority 4 (High)*:
   - Synthesize 5D/10D/20D calibrated probabilities + Horizon + Fundamental Score + HMM Regime + Risk Tier + Conflicts into deterministic `BUY / HOLD / SELL` with conviction and guardrails, and surface it on `forecasting-lab.html`.
5. **Documentation Sync** — *Priority 5 (Quick Win)*:
   - Update README/UI docs so 5D threshold consistently states `±2.0%` (matching `train_and_serialize_candidate_models.py` and `model_registry.py`), and clearly document the 2024 temperature fit caveat and `±2%` KSE-100 HMM proxy in `candidate_10d_tnh.joblib`.

### Deferred to FYP2 (Out of FYP1 Final Scope)
- Agent 1 (LLM Consultant fine-tuning / tool-calling), Agent 2 (`pgvector` + historical analog RAG), Agent 3 (LLM dialectic Disconfirmation), live `track_c` daily news re-scoring integration into ML models, and automated portfolio email alerts.
