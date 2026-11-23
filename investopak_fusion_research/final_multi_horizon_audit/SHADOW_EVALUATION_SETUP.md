# InvestOPak — 60-Session Prospective Shadow Evaluation Setup

**Document Date:** 2026-11-23 17:15:16  
**Target Horizon:** December 2026 – February 2027 (60 PSX Trading Sessions)  
**Database:** `shadow_evaluation.db` (SQLite Schema Initialized)  

---

## 1. Operating Rules

1. **Zero Retraining:** All candidate model weights, temperature calibration scalars, and preprocessor medians are frozen.
2. **Daily Signal Generation:** Signals generated at 16:05 PKT following market close, signed with SHA-256 and committed to SQLite before next-day opening.
3. **Delayed Scoring:** Outcomes scored strictly after 5, 10, and 20 trading sessions elapse.
4. **Drift Monitoring:** Rolling 30-session ECE and accuracy tracked daily to detect regime shifts.