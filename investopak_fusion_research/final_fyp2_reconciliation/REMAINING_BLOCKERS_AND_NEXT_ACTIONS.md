# InvestOPak FYP-2 — Remaining Blockers & Next Actions Register

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  

---

## 1. Honest Disclosure of Outstanding Blockers

| Blocker / Dependency | Severity | Technical Description | Resolution Path |
| :--- | :---: | :--- | :--- |
| **1. FinBERT Human Annotation Pending** | **HIGH** | `human_evaluation_results.json` records 0 verified human annotations on the 250 evaluation holdout articles. | Conduct double-blind human annotation with PSX financial analysts using `ANNOTATION_GUIDELINES.md`. |
| **2. 60-Session Prospective Shadow Tracking** | **HIGH** | Out-of-sample models have only been evaluated retrospectively on historical folds (2021–2026). | Execute daily cron job `shadow_evaluation_runner.py` for 60 consecutive trading sessions before live capital promotion. |
| **3. Broker Execution API Integration** | **MEDIUM** | System currently generates decision-support signals and PDF reports but does not connect to live FIX/broker APIs. | Develop authenticated broker gateway for order dispatching post-shadow verification. |
| **4. Feature Flag Gating** | **LOW** | `ENABLE_CANDIDATE_V2_MODELS` is set to `False` by design. | Enable flag only after formal user sign-off and defense approval. |
