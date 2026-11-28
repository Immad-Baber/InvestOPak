# InvestOPak — Final Regression Test Results (FYP1 Final)

**Execution Date:** 2026-11-28  
**Command:** `cd InvestOPak && python -m pytest tests -q --tb=short`

---

## 1. Summary
- **124 passed**, **9 skipped**, **1 pre-existing failure** (`340.39s`).
- All **8 tests** in `tests/test_fyp1_quantitative_engine.py` **PASSED** (including Risk Engine PIT & manual synthetic numerical reference, Sector Context, Unified Conflict Detector A–F, Corrected Recommendation Synthesizer, Live API `TestClient`, untouched production model SHA-256 hashes, and 10-stock forecast parity).
- **Pre-existing failure**: `tests/test_ml_engine.py::test_evaluate_experiment` (`ValueError: window shape cannot be larger than input array shape` inside `sklearn.ensemble._hist_gradient_boosting.binning._find_binning_thresholds` on `df_ogdc` under Python 3.14 / scikit-learn). This is in the legacy `ml_engine.py` experiment harness, unrelated to the FYP1 Final quantitative modules.
- **Database**: `backend.db.database` (`localhost:5432/investopak`) imported and initialized cleanly.
