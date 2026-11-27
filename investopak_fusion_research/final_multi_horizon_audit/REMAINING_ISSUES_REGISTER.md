# InvestOPak — Remaining Issues & Technical Debt Register

**Audit Timestamp:** 2026-11-23 17:15:16  
**Status:** ALL CRITICAL DEFECTS RESOLVED; OPERATIONAL GUARDRAILS SPECIFIED  

---

| Issue ID | Severity | Description | Current Status | Remediation Plan |
| :--- | :---: | :--- | :---: | :--- |
| **ISS-01** | High | Test-set reuse on 2021-2026 data creates risk of selection bias. | Mitigated | Enforce 60-session prospective shadow evaluation before live capital deployment. |
| **ISS-02** | High | Active trading fee drag (0.40% friction) destroys unconditional 3-class returns. | Resolved | Deploy Two-Stage Volatility Filter to trade only high-magnitude breakout signals. |
| **ISS-03** | Medium | Pre-2021 financial statement missingness limits fundamental tree utility. | Resolved | Implemented train-only median imputation + explicit missingness indicator flags. |
| **ISS-04** | Low | KSE-100 parquet missed 9 calendar dates dropping 276 rows in inner merge. | Resolved | Left join with forward-filling implemented; full 135,951 cohort preserved. |
| **ISS-05** | Low | PDF report export endpoint missing in FastAPI backend. | Open (FYP-2) | Add WeasyPrint PDF generator route in backend before final submission. |