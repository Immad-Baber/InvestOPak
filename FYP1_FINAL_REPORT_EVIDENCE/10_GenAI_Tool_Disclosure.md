# 10 — External Tool / API / GenAI Disclosure (Form 13)

| Tool / Model / API | Where Used | Contribution | Classification | Student Contribution & Validation |
| :--- | :--- | :--- | :--- | :--- |
| **`ProsusAI/finbert`** (HuggingFace) | `module 2 news sentiment analysis/` | Pretrained financial sentiment classification | **Core-Assist** | PSX stock-news mapping, human-label validation (`60.4%`, `+16.4%` over baseline), sector fallback |
| **`scikit-learn` (`HistGradientBoostingClassifier`), `hmmlearn`, `shap`, `scipy`** | `InvestOPak/backend/`, `investopak_fusion_research/` | ML training, 3-state Gaussian HMM, SHAP attributions, temperature scaling | **Support / Core-Assist** | Custom purged walk-forward splitting, `StrictTrainPreprocessor`, leakage audits |
| **`pypsx`, `psxdata`, `feedparser`** | `live_market.py`, `news.py` | Live PSX market quotes & RSS news ingestion | **Support** | Ticker alias resolution (`ENGROH`), sector assignment, discontinuity checks |
| **Antigravity (Google DeepMind) / Gemini** | Repository auditing, leakage verification, isolated scratch experiments, documentation | Codebase audits, test execution, experiment scripts, evidence generation | **Core-Assist** *(requires student confirmation)* | Student directed requirements, approved fixes, and validated outputs via `pytest` & audits |
| **ChatGPT / Claude (if used)** | *(Requires student confirmation)* | Potential brainstorming / drafting | **Support** *(if used)* | Student must confirm exact usage before final Form 13 submission |
