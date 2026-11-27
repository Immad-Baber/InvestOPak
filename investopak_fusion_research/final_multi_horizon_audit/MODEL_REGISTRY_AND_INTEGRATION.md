# InvestOPak — FYP-2 Model Registry & API Integration Guide

**Document Date:** 2026-11-23 17:15:15  
**API Version:** InvestOPak FastAPI 0.2.0-candidate  
**Feature Flag:** `ENABLE_CANDIDATE_V2_MODELS = False` (Disabled by default)  

---

## 1. Candidate Model Architecture Overview

- **5-Day Horizon (`V2_H5_EXPANDING_TN`):** Technical + FinBERT news model forecasting 5-day return terciles (Threshold +-2.0%). Accuracy: **40.85%**.
- **10-Day Horizon (`V2_H10_EXPANDING_TN`):** Technical + FinBERT news model forecasting 10-day return terciles (Threshold +-2.5%). Accuracy: **42.50%**.
- **20-Day Horizon (`V2_H20_EXPANDING_TFNH`):** Full Fusion model forecasting 20-day binary direction (Up vs Down). Accuracy: **56.03%**.

---

## 2. API Endpoints

- `GET /api/v2/models/registry`: Returns all registered candidate models, checksums, and evaluation metrics.
- `GET /api/v2/predict/{ticker}?horizon=5|10|20`: Generates calibrated forward probabilities with data freshness warnings.
- **Safety Guarantee:** Legacy endpoints (`/api/ml/predict/{ticker}`, `/api/engine/status`) continue serving `investopak_production_models.pkl` with strictly zero modification.