# InvestOPak FYP-2 — Prospective Shadow Evaluation Protocol

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Database File:** `investopak_fusion_research/final_fyp2_reconciliation/shadow_evaluation.db`  
**Runner Script:** `investopak_fusion_research/final_fyp2_reconciliation/shadow_evaluation_runner.py`  

---

## 1. 60-Session Forward Evaluation Protocol

To satisfy institutional deployment gates without risking capital, InvestOPak enforces a mandatory 60-session prospective shadow tracking phase:

1. **Daily Execution:** At 16:00 PKT (post-market close), `shadow_evaluation_runner.py` executes automatically via task scheduler.
2. **Prediction Logging:** Records candidate model predictions, probabilities, and Tri-Agent verdicts for all 102 canonical stocks into SQLite table `shadow_predictions`.
3. **Outcome Resolution:** Once $t + k$ trading sessions have elapsed, records actual close prices and realized returns into `shadow_outcomes`.
4. **Drift & Degradation Gates:**
   - Model accuracy must not fall below 40.0% on 10d 3-class over 60 sessions.
   - Brier score must remain $\le 0.65$.
   - Population Stability Index (PSI) on probability distributions must remain $< 0.10$.
