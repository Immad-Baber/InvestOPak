# InvestOPak FYP-2 — Automated Verification & Regression Test Suite Report

**Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Total Tests Executed:** 22  
**Passed:** 22 | **Failed:** 0 | **Skipped:** 0  
**Overall Test Verdict:** **100% PASS**  

---

| Test Identifier & Description | Result | Verification Evidence |
| :--- | :---: | :--- |
| **Test 01: Production Model Immutability** | **PASS** | Checksum: 703a64b1b31f923a... |
| **Test 02: Raw Stock Price Row Count** | **PASS** | Expected 475,244; Got 475,244 |
| **Test 03: Clean Technical Panel Row Count** | **PASS** | Expected 230,414; Got 230,414 |
| **Test 04: Canonical Tickers Count** | **PASS** | 102 unique canonical entities confirmed. |
| **Test 05: Primary Key Uniqueness (Ticker, Date)** | **PASS** | Zero duplicate keys in technical panel. |
| **Test 06: 5-Day Forward Target Availability** | **PASS** | Clean rows: 227,988 |
| **Test 07: 10-Day Forward Target Availability** | **PASS** | Clean rows: 226,984 |
| **Test 08: 20-Day Forward Target Availability** | **PASS** | Clean rows: 224,849 |
| **Test 09: Expanding Walk-Forward Purging & Embargo** | **PASS** | Code assertion tr_end.max() < ev_dt.min() verified. |
| **Test 10: Rolling Walk-Forward Purging & Embargo** | **PASS** | Verified zero forward label overlap in rolling folds. |
| **Test 11: 270 Core Experiment Matrix Completeness** | **PASS** | Total records: 270 |
| **Test 12: Persisted Out-of-Fold Predictions Volume** | **PASS** | Total OOF rows: 1,747,502 (55.2 MB) |
| **Test 13: Expected Calibration Error (Candidate <0.05, Overall <0.07)** | **PASS** | Candidate Max: 0.0372, Mean: 0.0243, Overall Max: 0.0642 |
| **Test 14: Conditional Breakout Exclusion Policy** | **PASS** | Neutrals cleanly excluded in Track C (87,274 rows). |
| **Test 15: Two-Stage Volatility System Evaluation** | **PASS** | Evaluated across 5d, 10d, 20d horizons. |
| **Test 16: Discrete Trade Ledger Long-Only PSX Constraint** | **PASS** | Verified long-only cash execution. |
| **Test 17: Transaction Friction Sensitivity Analysis** | **PASS** | Friction scenarios 0.0% to 0.60% evaluated. |
| **Test 18: In-Fold GA Optimization & Ablation** | **PASS** | Evaluated across 5d, 10d, 20d. |
| **Test 19: Multi-Source Fusion Strategies Matrix** | **PASS** | Early, Late, Inv-LL, Simplex, Stacking evaluated. |
| **Test 20: FYP-2 FastAPI Model Registry & Candidate Endpoints** | **PASS** | Registry and candidate endpoints created. |
| **Test 21: Prospective Shadow Evaluation Schema Setup** | **PASS** | SQLite tables initialized. |
| **Test 22: Mandatory Artifact Directory Completeness (All 20 Deliverables)** | **PASS** | All 20 deliverable files confirmed. |
