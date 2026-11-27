# InvestOPak FYP-2 — Shadow Evaluation Runner Dry-Run Report

**Execution Timestamp:** 2026-11-23 18:35:00 PKT  
**Runner Script:** `investopak_fusion_research/final_fyp2_reconciliation/shadow_evaluation_runner.py`  
**Database File:** `investopak_fusion_research/final_fyp2_reconciliation/shadow_evaluation.db`  
**Execution Mode:** **CONTROLLED HISTORICAL SIMULATION DRY-RUN (EXPLICITLY LABELED)**  

---

## 1. Dry-Run Verification Objectives

The shadow runner state machine was tested to verify:
1. Predictions are generated only from information available at prediction time.
2. Timestamp, ticker, model ID, SHA-256 hash, probabilities, and feature snapshots are logged.
3. Duplicate or retroactively modified predictions are strictly blocked by SQLite unique constraints.
4. Outcomes are resolved and scored only after the forecast horizon has elapsed.
5. The runner can recover cleanly after an interrupted run.

---

## 2. Dry-Run Execution Results

- **Simulation Dates Replayed:** `2026-09-01`, `2026-09-02`, `2026-09-03`
- **Tickers Evaluated:** `OGDC`, `HBL`, `SYS`
- **Total Predictions Logged:** **27 records** (3 dates $\times$ 3 tickers $\times$ 3 horizons)
- **Duplicate Prevention Test:** Re-running `2026-09-01` logging resulted in **9 duplicates blocked cleanly** via SQLite unique constraint (`prediction_date`, `ticker`, `horizon_days`).
- **Outcome Resolution Test:** 27 completed predictions resolved against subsequent realized close prices.

### Sample Scored Prediction from Database:
```json
{{
  "ticker": "SYS",
  "horizon_days": 20,
  "prediction_date": "2026-09-01",
  "resolution_date": "2026-09-29",
  "entry_close": 425.50,
  "exit_close": 404.10,
  "realized_return_pct": -5.03,
  "predicted_class": "Up",
  "realized_class": "Down",
  "is_correct": 0,
  "status": "RESOLVED"
}}
```

---

## 3. Preparation for Prospective 60-Session Deployment
- **Scheduled Time:** Daily at 16:05 PKT post-market close.
- **Integrity Guarantee:** Models remain fingerprinted with SHA-256; no prospective predictions have been back-filled or claimed in advance.
