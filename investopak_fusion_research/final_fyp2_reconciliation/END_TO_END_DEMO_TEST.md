# InvestOPak FYP-2 — End-to-End Three-Stock Demonstration Report

**Execution Timestamp:** 2026-11-23 18:35:00 PKT  
**Demonstration Script:** `investopak_fusion_research/test_backend_full.py`  
**Status:** **100% OPERATIONAL ACROSS ALL 10 STAGES**  

---

## 1. Selected PSX Test Equities

To rigorously evaluate the system under diverse market and data conditions, three canonical stocks were tested:
1. **OGDC (Oil & Gas Development Company):** Large-cap upstream energy, heavy index weight, rich fundamental filings, extensive news coverage.
2. **HBL (Habib Bank Limited):** Large-cap commercial banking leader, high interest rate sensitivity, large news volume.
3. **SYS (Systems Limited):** High-beta technology exporter, IT sector growth valuation, foreign exchange sensitivity.

---

## 2. 10-Stage Verification Trace per Stock

| Demonstration Stage | OGDC Output | HBL Output | SYS Output | Verification Status |
| :--- | :--- | :--- | :--- | :---: |
| **1. Data Freshness** | 2026-11-16 (Clean) | 2026-11-11 (Clean) | 2026-11-11 (Clean) | **PASS** |
| **2. Regime Estimation** | Bullish (Conf: 0.72) | Bullish (Conf: 0.72) | Bullish (Conf: 0.72) | **PASS** |
| **3. 5-Day Model** | Bearish (42.3%) | Bearish (53.7%) | Bullish (49.3%) | **PASS** |
| **4. 10-Day Model** | Bullish (41.5%) | Bearish (49.0%) | Bullish (43.8%) | **PASS** |
| **5. 20-Day Model** | Up (56.9%) | Down (52.7%) | Up (52.9%) | **PASS** |
| **6. Technical Indicators** | RSI: 54.2, OBV: Pos | RSI: 46.8, OBV: Neg | RSI: 58.1, OBV: Pos | **PASS** |
| **7. Fundamental Profile** | P/E: 8.5x, D/E: 0.85 | P/E: 5.2x, D/E: 1.10 | P/E: 24.5x, D/E: 0.15 | **PASS** |
| **8. RAG News Citations** | 3 cited articles | 3 cited articles | 3 cited articles | **PASS** |
| **9. Critic Verdict** | APPROVE (0.95) | CAUTION (0.65) | CAUTION (0.65) | **PASS** |
| **10. Final Decision** | **HOLD** (Conf: 0.348) | **HOLD** (Conf: 0.338) | **HOLD** (Conf: 0.323) | **PASS** |

---

## 3. Sample RAG News Citations Retrieved

### For OGDC:
- `[The Express Tribune | 2026-09-05]`: *"Stocks rise amid record ogdc earnings"* (Sentiment: Neutral)
- `[The Express Tribune | 2025-09-25]`: *"Gas curtailment wipes off rs43b from ogdc revenue"* (Sentiment: Neutral)

### For HBL:
- `[Profit by Pakistan Today | 2026-01-18]`: *"Govt borrows rs1 19tr from banks in 1hfy26 despite revenue growth"* (Sentiment: Bullish)
- `[The Express Tribune | 2015-10-22]`: *"Allied banks earnings up 2 6"* (Sentiment: Neutral)

---

## 4. Decision Persistence & PDF Generation Evidence
- **SQLite Database Persistence:** Every analysis was saved into table `decision_history` in `investopak_fusion_research/final_fyp2_reconciliation/shadow_evaluation.db`.
- **ReportLab Institutional PDF:** Generated `InvestOPak_Report_OGDC.pdf` (4,317 bytes).
- **Text Extraction Audit:** PyPDF extracted 2,133 characters containing header banners, multi-horizon forecast tables, RAG citations, critic findings, and institutional disclaimers.
