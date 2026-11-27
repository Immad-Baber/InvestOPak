# InvestOPak — FYP-2 System Implementation Gaps & Component Readiness Audit

**Audit Timestamp:** 2026-11-23 17:15:15  
**Target Release:** Final Year Project 2 (FYP-2) Production Delivery  

---

## 1. System Components Readiness Assessment

| Component / Subsystem | Status | Evidence in Codebase | Remaining Implementation Work |
| :--- | :---: | :--- | :--- |
| **1. Multi-Horizon ML Forecaster** | **IMPLEMENTED** | `run_final_multi_horizon_audit.py`, `model_registry.py`, 270 experiments verified. | Wire candidate routes to live Redis cache. |
| **2. Multi-Factor Scoring Engine** | **IMPLEMENTED** | `backend/service.py`, `backend/ml_engine.py`, 65 features. | Connect news sentiment weights. |
| **3. HMM Market Regime Classifier** | **IMPLEMENTED** | `backend/regime.py`, `hmm_engine.py` (3-state Gaussian HMM). | Automated daily KSE-100 close sync. |
| **4. In-Fold GA Optimization** | **IMPLEMENTED** | `backend/ga.py`, `backend/ga_worker.py`, SQLite job queue. | Mark as optional research module. |
| **5. Probability Calibration (ECE)** | **IMPLEMENTED** | `backend/calibration.py`, temperature scaling engine. | Connect 5d and 20d calibration pages. |
| **6. Explainability Engine (SHAP)** | **IMPLEMENTED** | `backend/explainability_engine.py`, TreeExplainer integration. | Pre-generate top-10 global feature plots. |
| **7. FinBERT News Sentiment Engine**| **IMPLEMENTED** | `backend/news.py`, `master_news_corpus.parquet`. | Automate live Dawn/BRecorder RSS scraper. |
| **8. Disconfirmation / Critic Agent**| **PARTIAL** | Rule-based conflict engine in `backend/conflicts.py`. | Upgrade to LLM reflection prompt with similar cases. |
| **9. Evidence & Similar Cases RAG** | **PARTIAL** | Historical search in `backend/track_record.py`. | Vector DB embedding for semantic macro regime search. |
| **10. PDF Report Export** | **MISSING** | HTML templates present in `frontend/`. | Implement `WeasyPrint` / `reportlab` PDF generator endpoint. |

---

## 2. Key Architectural Recommendations for FYP-2

1. Complete the Disconfirmation Critic agent to cross-examine bullish ML signals against bearish fundamental ratios.
2. Add PDF export endpoint for student and institutional investment reports.
3. Maintain candidate V2 models behind feature flags until the 60-session shadow evaluation is complete.