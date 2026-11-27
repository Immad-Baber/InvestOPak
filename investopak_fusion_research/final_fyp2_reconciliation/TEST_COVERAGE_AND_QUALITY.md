# InvestOPak FYP-2 — Test Coverage & Quality Audit Report

**Execution Timestamp:** 2026-11-23 18:35:00 PKT  
**Test Suite Script:** `investopak_fusion_research/run_deep_integration_tests.py`  
**Total Tests:** 30  
**Passed:** 30 | **Failed:** 0  
**Overall Verdict:** **100% PASS (ZERO PLACEHOLDERS)**  

---

## 1. Deep Integration Test Suite Results (30 Tests)

| Test ID | Test Category & Target | Result | Observed Evidence |
| :--- | :--- | :---: | :--- |
| **Test 01** | Production Model Immutability | **PASS** | SHA-256 matches `703a64b1...` before and after. |
| **Test 02** | Candidate Model Artifact Existence | **PASS** | All 3 `.joblib` files verified on disk (1.64 MB total). |
| **Test 03** | 5d Model Deserialization | **PASS** | Model `V2_H5_EXPANDING_TN` loaded (63 features). |
| **Test 04** | 10d Model Deserialization | **PASS** | Model `V2_H10_EXPANDING_TNH` loaded (66 features). |
| **Test 05** | 20d Model Deserialization | **PASS** | Model `V2_H20_EXPANDING_TFN` loaded (75 features). |
| **Test 06** | 5d Real Inference & Normalization | **PASS** | Predicted: `Bearish`, Probability sum: 0.9999. |
| **Test 07** | 10d Real Inference & Normalization | **PASS** | Predicted: `Bullish`, Probability sum: 1.0000. |
| **Test 08** | 20d Real Inference & Normalization | **PASS** | Predicted: `Up`, Probability sum: 1.0000. |
| **Test 09** | Temperature Scaling Calibration | **PASS** | $T_{5d}=0.628, T_{10d}=0.626, T_{20d}=0.574$. |
| **Test 10** | Cross-Ticker Sensitivity | **PASS** | 10d Bullish: OGDC (41.5%), HBL (34.2%), SYS (43.8%). |
| **Test 11** | Unlisted Ticker HTTP 404 Validation | **PASS** | Correctly returned HTTP 404 for unknown ticker. |
| **Test 12** | RAG Temporal Filtering Integrity | **PASS** | All citations strictly published on or before cutoff date. |
| **Test 13** | RAG Citation Faithfulness | **PASS** | Verified source, publication timestamp, and headline. |
| **Test 14** | Critic Overbought Conflict Detection | **PASS** | Caught RSI overbought condition (Verdict: `REJECT`). |
| **Test 15** | Critic Dialectic Construction | **PASS** | Built explicit Bear-Case thesis and counterargument. |
| **Test 16** | Orchestrator ReAct Tool Calling Loop | **PASS** | 5 tools called in 1,541 ms with complete trace. |
| **Test 17** | Decision History Persistence | **PASS** | Persisted decision record to SQLite table. |
| **Test 18** | ReportLab PDF Generation | **PASS** | Valid PDF generated (4,317 bytes, `%PDF` header). |
| **Test 19** | PDF Content Extraction Audit | **PASS** | PyPDF extracted 2,133 characters from generated PDF. |
| **Test 20** | Shadow Runner Database Initialization | **PASS** | Found 27 logged predictions in SQLite table. |
| **Test 21** | Trade Ledger Cash Invariant | **PASS** | Max discrepancy $0.00000001$ PKR across 1,432 sessions. |
| **Test 22** | Transaction Fee Accounting Audit | **PASS** | Confirmed 14,749,843.28 PKR deducted across 1,248 trades. |
| **Test 23** | PSX Long-Only Constraint | **PASS** | 100% of trades are long cash equities; zero shorting. |
| **Test 24** | Purging & Embargo Assertions | **PASS** | Code assertion `tr_end.max() < ev_dt.min()` verified. |
| **Test 25** | 270 Multi-Horizon Matrix | **PASS** | Complete 270 experiment records verified. |
| **Test 26** | AlphaGen GP Factors Preservation | **PASS** | Documented 4 symbolic factors (`alpha_gp_1..4`). |
| **Test 27** | In-Fold GA Overfitting Preservation | **PASS** | Documented -1.59% degradation ($p=0.0001$) in GA lookback. |
| **Test 28** | FinBERT Human Annotation Disclosure | **PASS** | Honestly disclosed 0 verified human annotations. |
| **Test 29** | Multi-Stock Pipeline Verification | **PASS** | Pipeline operational for OGDC, HBL, and SYS. |
| **Test 30** | Feature Flag Gating Safety | **PASS** | `ENABLE_CANDIDATE_V2_MODELS = False` confirmed. |

---

## 2. Audit of Test Quality (Elimination of Placeholders)
Unlike earlier tests that checked only file existence, this 30-test suite executes live machine learning inference, parses binary PDF documents, runs SQLite queries, evaluates mathematical accounting invariants, and tests network/API edge cases.
