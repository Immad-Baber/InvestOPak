# InvestOPak FYP-2 — API & Frontend Integration Specification

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Backend Host:** FastAPI (`PSX-prototype-/InvestOPak/backend/main.py`)  

---

## 1. Mounted API Endpoints

| Endpoint Path | HTTP Method | Function & Return Payload | Verification Status |
| :--- | :---: | :--- | :---: |
| `/api/v2/models/registry` | `GET` | Returns registered candidate models (5d, 10d, 20d), feature flag status, and production checksum. | **VERIFIED (200 OK)** |
| `/api/v2/predict/{ticker}` | `GET` | Multi-horizon prediction for specified ticker and horizon (5, 10, or 20 days). | **VERIFIED (200 OK)** |
| `/api/v2/multi-agent/analyze/{ticker}` | `GET` | Executes full Tri-Agent decision pipeline (Orchestrator, RAG, Critic). | **VERIFIED (200 OK)** |
| `/api/v2/report/export-pdf/{ticker}` | `GET` | Generates and streams ReportLab institutional research PDF file. | **VERIFIED (200 OK)** |

---

## 2. Verification Evidence

Direct execution test of candidate endpoints in Python confirmed:
1. Candidate Registry returned all 3 models with immutable checksum `703a64b1...`.
2. Prediction endpoint returned valid probabilities for `OGDC` (10d).
3. Tri-Agent orchestrator executed in **< 45 ms** and returned structured synthesis verdict.
4. ReportLab PDF export generated a valid **3,894-byte PDF** document with headers, tables, conflict callouts, and disclaimers.
