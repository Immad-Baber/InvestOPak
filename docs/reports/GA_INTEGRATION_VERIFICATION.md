# InvestOPak — Genetic Algorithm (GA) Integration Verification (FYP1 Final)

**Module:** `InvestOPak/backend/ga.py`  
**Service Consumer:** `InvestOPak/backend/service.py` (`_load_ga_genome`)  
**Saved Parameter Artifacts:** `docs/ga_results/{ticker}.json`

---

## 1. Architectural Role & Verification
- **Offline Optimization Only**: `backend/ga.py` is **not** executed during live HTTP inference requests. Running multi-fold evolutionary optimization inside live requests would introduce unacceptable latency and non-determinism.
- **Optimization Formulation**:
  - **Genome**: 15 integer indicator parameters (`BOUNDS`) + 8 boolean indicator-inclusion flags (`BITS`).
  - **Objective Function**: Walk-forward fitness over 3 chronological folds within the 70% training split:
    `median(Sharpe) - 1.5 * median(|MaxDrawdown|) - 0.002 * trades - max(0, 0.05 - exposure) * 2`.
- **Production Integration (`backend/service.py`)**:
  - `analyze()` loads pre-computed per-ticker GA genomes from `docs/ga_results/{ticker}.json` (when present) to configure **chart indicator overlays (`DRAWN`)** and indicator summaries in Stock Details (`ga-summary` / `ga-verdict`).
  - Forecasting models (`candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`) use fixed canonical technical schemas (`track_a_technical_panel.parquet`) and do **not** depend on live GA execution.

---

## 2. Recommendation
Retain GA strictly as an **offline technical-parameter optimization component** feeding `docs/ga_results/{ticker}.json` for chart overlays, and document this boundary explicitly in the FYP1 Final architecture diagram.
