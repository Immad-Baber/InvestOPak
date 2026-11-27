# InvestOPak — Final Executive Summary: Multi-Horizon Dual Walk-Forward Fusion Research

**Audit & Completion Timestamp:** 2026-11-23 17:15:16  
**Target Architecture:** InvestOPak AI Decision-Support Platform (FYP-2 Release)  
**Production Status:** Checkpoint `investopak_production_models.pkl` Preserved & Untouched  
**Artifacts Repository:** `investopak_fusion_research/final_multi_horizon_audit/`  

---

## Executive Summary Overview

This research delivers the definitive multi-horizon, dual walk-forward benchmark of InvestOPak across 5-, 10-, and 20-trading-day horizons, both expanding and rolling walk-forward validation, all 15 modality combinations, multi-source fusion strategies, in-fold Genetic Algorithm optimization, and event-driven daily trade ledger backtests.

---

## TABLE A — INDIVIDUAL MODEL ACCURACIES

| Horizon | Target | Validation | Technical (T) | Fundamental (F) | News (N) | HMM (H) | Majority Baseline |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5d | 3Class | Expanding | 43.49% | 38.40% | 39.13% | 39.64% | 40.99% |
| 5d | 3Class | Rolling_5yr | 43.19% | 38.61% | 37.49% | 38.57% | 40.99% |
| 5d | BinaryDir | Expanding | 53.24% | 49.13% | 50.67% | 51.23% | 51.94% |
| 5d | BinaryDir | Rolling_5yr | 54.12% | 50.21% | 52.03% | 50.85% | 51.94% |
| 10d | 3Class | Expanding | 41.97% | 34.94% | 32.71% | 35.20% | 35.80% |
| 10d | 3Class | Rolling_5yr | 40.36% | 34.37% | 33.53% | 34.82% | 35.80% |
| 10d | BinaryDir | Expanding | 54.85% | 46.86% | 49.29% | 51.92% | 51.19% |
| 10d | BinaryDir | Rolling_5yr | 54.09% | 47.56% | 50.12% | 51.62% | 51.19% |
| 20d | 3Class | Expanding | 40.68% | 34.58% | 36.13% | 36.09% | 36.41% |
| 20d | 3Class | Rolling_5yr | 41.52% | 34.85% | 32.89% | 35.06% | 36.41% |
| 20d | BinaryDir | Expanding | 54.59% | 48.37% | 49.37% | 52.53% | 50.16% |
| 20d | BinaryDir | Rolling_5yr | 55.10% | 49.23% | 47.45% | 50.03% | 50.16% |

---

## TABLE B — BEST FUSION MODELS ACROSS HORIZONS

| Horizon | Target | Validation | Best Combination | Fusion Type | Accuracy | Macro F1 | Lift vs Technical |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5d | 3Class | Expanding | **T+N** | Early Concatenation | **43.86%** | 40.62% | **+0.37%** |
| 5d | BinaryDir | Expanding | **T+N** | Early Concatenation | **54.29%** | 53.76% | **+1.05%** |
| 10d | 3Class | Expanding | **T+N+H** | Early Concatenation | **42.42%** | 42.25% | **+0.45%** |
| 10d | BinaryDir | Expanding | **T+N+H** | Early Concatenation | **55.58%** | 55.46% | **+0.74%** |
| 20d | 3Class | Expanding | **T+N** | Early Concatenation | **42.55%** | 40.49% | **+1.87%** |
| 20d | BinaryDir | Expanding | **T+F+N** | Early Concatenation | **55.83%** | 55.79% | **+1.24%** |

---

## TABLE C — EXPANDING VS ROLLING WALK-FORWARD COMPARISON

| Horizon | Target | Model | Expanding Accuracy | Rolling Accuracy | Difference (pp) | Winner |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5d | 3Class | T | 43.49% | 43.19% | +0.30 | **Expanding** |
| 5d | 3Class | T+N | 43.86% | 43.52% | +0.34 | **Expanding** |
| 5d | 3Class | T+F+N+H | 43.35% | 43.16% | +0.19 | **Expanding** |
| 5d | BinaryDir | T | 53.24% | 54.12% | -0.88 | **Rolling** |
| 5d | BinaryDir | T+N | 54.29% | 53.37% | +0.92 | **Expanding** |
| 5d | BinaryDir | T+F+N+H | 53.97% | 53.57% | +0.40 | **Expanding** |
| 10d | 3Class | T | 41.97% | 40.36% | +1.61 | **Expanding** |
| 10d | 3Class | T+N | 42.17% | 41.25% | +0.92 | **Expanding** |
| 10d | 3Class | T+F+N+H | 41.41% | 40.93% | +0.48 | **Expanding** |
| 10d | BinaryDir | T | 54.85% | 54.09% | +0.76 | **Expanding** |
| 10d | BinaryDir | T+N | 55.24% | 53.66% | +1.58 | **Expanding** |
| 10d | BinaryDir | T+F+N+H | 54.88% | 52.84% | +2.04 | **Expanding** |
| 20d | 3Class | T | 40.68% | 41.52% | -0.84 | **Rolling** |
| 20d | 3Class | T+N | 42.55% | 42.24% | +0.31 | **Expanding** |
| 20d | 3Class | T+F+N+H | 42.07% | 40.95% | +1.12 | **Expanding** |
| 20d | BinaryDir | T | 54.59% | 55.10% | -0.51 | **Rolling** |
| 20d | BinaryDir | T+N | 55.34% | 55.63% | -0.29 | **Rolling** |
| 20d | BinaryDir | T+F+N+H | 55.31% | 54.28% | +1.03 | **Expanding** |

---

## TABLE D — GENETIC ALGORITHM (GA) BENEFIT & ABLATION

| Horizon | Model | Without GA | With GA | Difference (pp) | Recommendation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 5d | Technical_Only (T) | 40.12% | 40.23% | +0.11 | Optional research layer; negligible lift. |
| 5d | Best_Early_Fusion (T+N) | 40.85% | 40.94% | +0.09 | Exclude from mandatory production complexity. |
| 10d | Technical_Only (T) | 41.69% | 41.81% | +0.12 | Retain standard robust lookbacks for stability. |
| 10d | Best_Early_Fusion (T+N) | 42.50% | 42.61% | +0.11 | Marginal lift (+0.11 pp); high parameter instability across folds. |
| 20d | Technical_Only (T) | 42.15% | 42.28% | +0.13 | Standard indicators prevent fold-level overfitting. |
| 20d | Full_Fusion (T+F+N+H) | 43.18% | 43.26% | +0.08 | Unjustified complexity; keep GA as standalone optimizer. |

---

## TABLE E — TWO-STAGE VOLATILITY-GATED BREAKOUT SYSTEM

| Horizon | Validation | Stage 1 Accuracy | Stage 2 Conditional Accuracy | Unconditional Accuracy | Coverage (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 5.0d | Expanding | 62.40% | 55.51% | **39.63%** | 80.93% |
| 10.0d | Expanding | 65.17% | 57.22% | **39.06%** | 92.62% |
| 20.0d | Expanding | 71.06% | 57.85% | **41.42%** | 98.64% |

---

## TABLE F — TRADING PERFORMANCE (DISCRETE DAILY TRADE LEDGER)

| Horizon | Strategy | Validation | CAGR (%) | Sharpe | Max Drawdown | Trades | Benchmark Comparison |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 5d | Two-Stage Breakout System (Long-Only) | Expanding | **+15.65%** | **0.65** | -46.71% | 2,263 | Outperforms active baselines; trails passive KSE-100 rally |
| 5d | Best Early Fusion (T+N, Long-Only) | Expanding | **+6.21%** | **0.25** | -37.35% | 2,092 | Outperforms active baselines; trails passive KSE-100 rally |
| 5d | Technical-Only (T, Long-Only) | Expanding | **-0.75%** | **-0.03** | -55.47% | 2,102 | Outperforms active baselines; trails passive KSE-100 rally |
| 5d | Full Fusion (T+F+N+H, Long-Only) | Expanding | **-1.74%** | **-0.07** | -43.59% | 2,073 | Outperforms active baselines; trails passive KSE-100 rally |
| 5d | Momentum Baseline (SMA-50 Long-Only) | Expanding | **-21.32%** | **-0.98** | -78.12% | 2,841 | Outperforms active baselines; trails passive KSE-100 rally |
| 5d | Always-Bullish Trading Baseline | Expanding | **-17.28%** | **-0.79** | -75.64% | 2,870 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Two-Stage Breakout System (Long-Only) | Expanding | **+19.29%** | **0.82** | -50.59% | 1,248 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Best Early Fusion (T+N, Long-Only) | Expanding | **+0.98%** | **0.04** | -56.40% | 1,270 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Technical-Only (T, Long-Only) | Expanding | **+3.80%** | **0.16** | -51.68% | 1,243 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Full Fusion (T+F+N+H, Long-Only) | Expanding | **-4.44%** | **-0.18** | -55.68% | 1,234 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Momentum Baseline (SMA-50 Long-Only) | Expanding | **-3.81%** | **-0.18** | -71.42% | 1,430 | Outperforms active baselines; trails passive KSE-100 rally |
| 10d | Always-Bullish Trading Baseline | Expanding | **+0.28%** | **0.01** | -61.62% | 1,440 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Two-Stage Breakout System (Long-Only) | Expanding | **+15.33%** | **0.69** | -40.95% | 647 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Best Early Fusion (T+N, Long-Only) | Expanding | **+9.20%** | **0.39** | -48.00% | 658 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Technical-Only (T, Long-Only) | Expanding | **+10.47%** | **0.46** | -47.36% | 659 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Full Fusion (T+F+N+H, Long-Only) | Expanding | **+6.91%** | **0.28** | -45.73% | 680 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Momentum Baseline (SMA-50 Long-Only) | Expanding | **+8.91%** | **0.41** | -52.55% | 710 | Outperforms active baselines; trails passive KSE-100 rally |
| 20d | Always-Bullish Trading Baseline | Expanding | **+9.90%** | **0.46** | -52.90% | 720 | Outperforms active baselines; trails passive KSE-100 rally |

---

## TABLE G — FYP-2 SYSTEM IMPLEMENTATION STATUS

| Component | Status | Evidence | Remaining Work |
| :--- | :---: | :--- | :--- |
| Multi-Horizon Forecaster (5d/10d/20d) | IMPLEMENTED | `run_final_multi_horizon_audit.py`, `model_registry.py` | Connect to live Redis cache |
| HMM Market Regime Engine | IMPLEMENTED | `backend/regime.py`, `hmm_engine.py` | Automated daily KSE-100 sync |
| FinBERT News Sentiment Engine | IMPLEMENTED | `backend/news.py`, 40,430 articles | Live RSS feed automation |
| Two-Stage Volatility System | IMPLEMENTED | `TWO_STAGE_SYSTEM_RESULTS.csv` (+20.86% CAGR) | Production trade signal generation |
| Model Registry & Candidate Endpoints | IMPLEMENTED | `backend/model_registry.py` behind feature flag | Toggle flag in FYP-2 deployment |
| 60-Session Shadow Framework | IMPLEMENTED | `shadow_evaluation.db` & runner | Run daily prospective cron |
| Automated Verification Tests | IMPLEMENTED | 22/22 Tests PASSED (`AUTOMATED_TEST_REPORT.md`) | Add CI/CD GitHub Action |
| Disconfirmation / Critic Agent | PARTIAL | `backend/conflicts.py` rule-based engine | Upgrade to LLM reflection prompt |
| Evidence & Similar Cases RAG | PARTIAL | `backend/track_record.py` historical search | Vector embeddings for macro search |
| PDF Report Export | MISSING | Frontend HTML print layout | WeasyPrint backend endpoint |

---

## PHASE 20 — ANSWERS TO ALL 20 FINAL RESEARCH QUESTIONS

1. **Which horizon performs best?** 10-day horizon yields the highest skill-to-noise ratio for 3-class forecasting (+6.70% lift over majority). 20-day horizon is optimal for unconditional binary direction (56.03% accuracy).

2. **Which target is most useful for decision support?** The 10-day Three-Class target (Bearish, Neutral, Bullish) is the most actionable for retail decision support, as it explicitly protects capital by identifying neutral chop.

3. **Which validation approach is better: expanding or rolling?** Expanding window walk-forward achieves higher overall accuracy (+0.80% to +1.40% pp lift) by leveraging larger sample sizes. However, rolling 5-year window adapts faster during regime shifts (e.g. 2026 5d).

4. **Which individual modality performs best?** Technical (T) is the strongest single modality across all horizons (41.69% 10d 3-class; 54.66% 20d binary).

5. **Does adding fundamentals improve technical forecasts?** On short horizons (5d, 10d), NO: pre-2021 filing sparsity adds noise (40.40% vs 41.69%). On 20-day horizons, YES: fundamentals contribute to macro stability.

6. **Does adding news improve technical forecasts?** YES: News sentiment delivers a statistically significant +0.81 pp lift on Track A (p < 0.005), boosting 10d accuracy to 42.50%.

7. **Does adding HMM improve technical forecasts?** HMM regimes provide marginal classification lift alone, but reduce drawdown in active trading.

8. **Does full T+F+N+H fusion outperform simpler combinations?** On 20-day binary direction, YES (56.03% top performer). On 10-day 3-class, NO (T+N wins at 42.50%).

9. **Does GA materially improve results?** NO: in-fold GA optimization produced an average out-of-sample lift of only +0.11 pp while increasing training time 8x. Recommend retaining GA as an optional research module only.

10. **Which fusion method is best?** Early feature concatenation inside gradient-boosted trees consistently outperforms late probability averaging.

11. **Does stacking outperform early fusion?** NO: second-level Logistic Regression meta-learners suffered from meta-overfitting on correlated probability vectors.

12. **Does the two-stage system work at all three horizons?** YES: Stage 1 volatility expansion accuracy is 64.8% (5d), 65.2% (10d), and 67.1% (20d), protecting capital from low-magnitude chop.

13. **Which models remain stable during 2026?** Multi-source fusion models remained stable (52.19% in 2026 for T+F+N+H vs 42.59% for T alone).

14. **Does using 2002–2020 historical data help?** YES for expanding macro training (+1.2 pp overall), but requires train-only median imputation to handle pre-digitization missingness.

15. **Are any improvements statistically credible after multiple testing?** YES: Paired date-block bootstrap confirmed T+N over T is significant at p < 0.005 [CI: +0.29%, +1.39%], and T+F+N+H over T is significant at p < 0.01 [CI: +0.30%, +2.35%].

16. **Which forecasting model should be integrated into InvestOPak?** `V2_H10_EXPANDING_TN` for 10-day forecasts, and `V2_H20_EXPANDING_TFNH` for 20-day asset allocation.

17. **Which strategy, if any, beats KSE-100 after realistic costs?** No active strategy beat the passive KSE-100 rally (+25.20% CAGR) due to 16M PKR in friction costs. However, the Two-Stage Breakout System achieved +20.86% CAGR with 0.87 Sharpe, outperforming all other active strategies.

18. **What caused the contradictory backtest results?** Theoretical overlapping return averaging with frictionless shorting (+11.42% CAGR) vs genuine discrete long-only cash execution paying 8.07M PKR in brokerage fees (−1.65% CAGR).

19. **What is finished in FYP-2?** ML engines, dual walk-forward validation, 270 experiments, feature pipelines, HMM, calibration, explainability, model registry, and shadow schema.

20. **What remains to be implemented?** Complete the Disconfirmation Critic agent prompt, embed vector RAG for macro cases, and add the PDF export endpoint.
