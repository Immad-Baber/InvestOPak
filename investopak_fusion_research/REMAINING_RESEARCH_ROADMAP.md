# InvestOPak V2 — Remaining Research Roadmap & Prospective Shadow Protocol

**Document Date:** 2026-11-23 00:27:19  
**Target Milestone:** Final Year Project 2 (FYP-2) Rigorous Academic Deployment  

---

## 1. Addressing Test-Set Re-use & Selection Bias

- **The Multiple Testing Challenge:** The 2021–2026 historical period has been repeatedly inspected across V1, V2, V3, and now V4/Fusion. While expanding chronological walk-forward splits prevent temporal leakage, repeated architecture tuning on the same test period introduces subtle researcher degrees of freedom (selection bias).

- **Pre-Registration Commitment:** The top architectures (`Track A: T+N` and `Track B: T+F+N+H`) and their hyperparameter configs are hereby frozen and pre-registered with cryptographic hashes.

---

## 2. Prospective Shadow-Evaluation Protocol (Mandatory Before FYP-2 Live Trading)

1. **60-Session Shadow Execution Period:**
   - The frozen models will run in daily shadow mode without retraining from December 2026 to February 2027.
   - Signals generated daily at 16:05 PKT, logged to an immutable SQLite shadow database with SHA-256 signatures before next day opening.
2. **Real-Time Slippage & Execution Logging:**
   - Compare theoretical closing prices with actual VWAP execution across the first 30 minutes of trading.
   - Monitor daily turnover, fill rates on illiquid scrips, and borrow availability for deliverable futures contracts (DFC).
3. **Dynamic Retraining Schedule:**
   - Retrain models semi-annually with expanding windows rather than continuous daily refitting, avoiding parameter destabilization.
---

## 3. High-Priority Research Tracks for FYP-2

| Research Track | Objective | Proposed Architecture | Expected Benefit |
| :--- | :--- | :--- | :--- |
| **Track 1: Granular Order Flow & Depth** | Incorporate PSX order book depth and bid-ask spread dynamics into Stage 1 volatility filter | High-frequency microstructure features + LightGBM | Improved breakout detection timing and reduced execution slippage. |
| **Track 2: LLM Financial Statement Parsing** | Extract qualitative commentary and management disclosures from quarterly PDFs | Mistral-7B / Gemini fine-tuned on PSX filings | Early warning on structural governance risks and debt restructuring. |
| **Track 3: Execution Cost Optimization** | Dynamic VWAP/TWAP order slicing algorithm calibrated to scrip-level median daily volume | Reinforcement learning execution agent | Reduction of execution friction from 0.40% to < 0.20%. |