# InvestOPak — FYP1 Final Scientific Corrections & Acceptance Report

**Date:** 2026-11-28 | **Branch:** `chore/final-pipeline-consolidation` | **Git Push:** None (preserved local)

## 1. Completed Corrective Tasks
1. **Temporal Leakage & OOS Calibration**: Audited all features (`0` leaked columns), trained separately versioned purged `v2` checkpoints (`<= 2023` purged train, `2024` purged OOS calibration, `2025–2026` retrospective post-selection evaluation), and preserved original production checkpoints + SHA-256 hashes.
2. **Risk Engine**: Added `< 20` session guard (`risk_classification = "Unavailable"`), verified all 15 metrics, and added manual synthetic numerical reference tests.
3. **Recommendation Synthesizer**: Fixed bearish risk dampening (always toward `0`), suppressed `BUY` when `Neutral` dominates, added `risk_tolerance` (`conservative`/`balanced`/`aggressive`), distinguished `HOLD` (`is_holding=True`) vs `WAIT` (`is_holding=False`), and filtered conflicts by selected horizon.
4. **Frontend & Regression**: Added Unified Conflicts, Risk Tolerance, and Holding toggle to `stock-details.html`; ran full regression suite (`124 passed, 9 skipped, 1 pre-existing failure` in `test_ml_engine.py::test_evaluate_experiment`; all `8/8` tests in `test_fyp1_quantitative_engine.py` passed); verified `localhost:5432/investopak` DB config and live `HTTP 200` responses.
5. **Preserved Scope**: FinBERT, Module 2 news pipeline, news UI, and FYP2 LLM/RAG/Disconfirmation agents remain untouched.
