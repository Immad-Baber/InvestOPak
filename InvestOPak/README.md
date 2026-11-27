# InvestOPak — AI-Assisted Investment Decision Platform for PSX

InvestOPak is a multi-horizon quantitative forecasting and AI-assisted decision-support platform designed specifically for the Pakistan Stock Exchange (PSX).

The platform combines technical indicator patterns, point-in-time fundamental analysis, FinBERT financial news sentiment, and Hidden Markov Model (HMM) regime detection to provide calibrated multi-horizon predictions (5D, 10D, and 20D) across PSX equities.

---

## 1. Quick Start Guide for Team Members

### Prerequisites
- Python 3.10+ (tested on Python 3.10, 3.11, 3.12, and 3.14)
- Git

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone -b chore/final-pipeline-consolidation https://github.com/Immad-Baber/InvestOPak.git
   cd InvestOPak
   ```

2. **Run the automated environment setup:**
   ```bash
   python setup_environment.py --quick
   ```
   *This script verifies directories, checks requirements, and ensures all checkpoints and datasets are in place.*

3. **Start the application:**
   ```bash
   cd InvestOPak
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```

4. **Access the Web Interface:**
   - **Forecasting Lab (Primary Demo)**: [http://localhost:8000/forecasting-lab.html](http://localhost:8000/forecasting-lab.html)
   - **Market Overview & Portfolio**: [http://localhost:8000/dashboard.html](http://localhost:8000/dashboard.html)
   - **System Health Diagnostics**: [http://localhost:8000/api/system/health](http://localhost:8000/api/system/health)
   - **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 2. Multi-Horizon Forecasting Methodology

InvestOPak utilizes specialized, calibrated Gradient Boosting models for each forecasting horizon:

| Horizon | Features | Classes | Model Algorithm | Target Definition | Validated Accuracy |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Day (5D)** | Technical (52) + News (11) = 63 | 3-class (Bearish / Neutral / Bullish) | HistGradientBoostingClassifier | Return vs ±1.5% threshold | **41.43%** (vs 33.3% random) |
| **10-Day (10D)** | Technical (52) + News (11) + HMM (3) = 66 | 3-class (Bearish / Neutral / Bullish) | HistGradientBoostingClassifier | Return vs ±2.5% threshold | **42.42%** (CI: 42.14%–42.58%) |
| **20-Day (20D)** | Technical (52) + Fundamental (12) + News (11) = 75 | Binary (Down / Up) | HistGradientBoostingClassifier | Return > 0.0% directional | **56.04%** (vs 50.0% random) |

All models feature Platt / temperature-scaled probability calibration to reflect real statistical confidence.

---

## 3. Architecture & Repository Structure

The production application is entirely self-contained within `InvestOPak/`:

```text
InvestOPak/
├── backend/
│   ├── data/                           # Audited Parquet datasets & stock CSVs
│   │   ├── track_a_technical_panel.parquet
│   │   ├── track_b_fundamental_panel.parquet
│   │   ├── track_c_news_panel.parquet
│   │   ├── fundamentals_pit_v2.parquet
│   │   ├── fundamentals_statements_cleaned.parquet
│   │   ├── company_financials_clean.csv
│   │   ├── master_news_corpus.parquet
│   │   ├── market_index_kse100_v2.parquet
│   │   └── stocks/                     # Individual OHLCV trading bars
│   ├── models/                         # Serialized trained model bundles
│   │   ├── candidate_5d_tn.joblib
│   │   ├── candidate_10d_tnh.joblib
│   │   ├── candidate_20d_tfn.joblib
│   │   └── candidate_models_manifest.json
│   ├── db/                             # PostgreSQL & SQLite persistence
│   │   ├── database.py
│   │   └── seed_all_fundamentals.py    # PIT statements seeder
│   ├── production_decision/            # Shadow-mode Decision Support Engine
│   ├── preprocessor.py                 # StrictTrainPreprocessor with backward compatibility
│   ├── model_registry.py               # Multi-horizon inference & PDF generator
│   ├── system_health.py                # Health monitoring endpoint
│   └── main.py                         # FastAPI server
├── frontend/                           # Client interface (HTML5/CSS3/Vanilla JS)
│   ├── forecasting-lab.html
│   ├── dashboard.html
│   ├── screener-demo.html
│   └── css/ & js/
└── README.md
```

---

## 4. Automated Verification Suite

To verify cross-machine portability, dynamic path discovery, database seeding, and forecast determinism:

```bash
# Run from repository root:
python test_cross_machine_portability.py
```

Expected result:
```
========================================================
  FINAL SUMMARY: 14/14 PORTABILITY TESTS PASSED
========================================================
```

---

## 5. Key Documentation & Audit Artifacts

- [`MODEL_DISCREPANCY_RECONCILIATION.md`](../MODEL_DISCREPANCY_RECONCILIATION.md): Complete forensic reconciliation of historical experiment attributions and feature schemas.
- [`POST_CLEANUP_VERIFICATION.md`](../POST_CLEANUP_VERIFICATION.md): Verification report covering regression, portability, and isolated fresh-clone testing.
- [`RESTORATION_INSTRUCTIONS.md`](../RESTORATION_INSTRUCTIONS.md): Step-by-step restoration instructions for all 29 archived research experiments.
- [`BACKUP_INVENTORY.json`](../BACKUP_INVENTORY.json): Cryptographic SHA-256 checksum inventory of critical datasets and models.
