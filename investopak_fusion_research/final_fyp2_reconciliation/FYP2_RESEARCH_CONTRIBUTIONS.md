# InvestOPak FYP-2 — Research Contributions & Academic Defense Summary

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  

---

## 1. Primary Research & Engineering Contributions

1. **Largest Forensic PSX Multi-Modal Benchmark (2002–2026):**
   - Constructed an institutional-grade, point-in-time audited dataset spanning 24 years, 102 canonical equities, 230,414 clean trading days, 16,840 fundamental filings, and 42,674 financial news articles.
2. **Dual Walk-Forward Multi-Horizon Framework (270 Experiments):**
   - Evaluated 5-, 10-, and 20-day forecasting horizons under both Expanding and 5-Year Rolling walk-forward paradigms across all 15 combinations of Technical, Fundamental, News, and HMM modalities.
3. **Rigorous Rejection of AlphaGen and GA Overfitting:**
   - Demonstrated through paired date-block bootstraps ($N=89,704$) that automated symbolic genetic programming and in-fold GA lookbacks do not produce statistically significant out-of-sample improvements and degrade on chronological holdouts.
4. **Realistic PSX Friction Reconciliation:**
   - Resolved conflicting backtest claims by modeling long-only cash equity execution with 0.40% round-trip friction, proving that active trading churn causes negative CAGR (-1.65%) unless filtered by a Two-Stage Breakout system (+19.29% net CAGR).
5. **Production-Ready Tri-Agent Decision-Support System:**
   - Architected an explainable multi-agent system combining quantitative candidate models, historical evidence RAG, and rule-based disconfirmation critics, fully integrated into FastAPI with ReportLab PDF export.
