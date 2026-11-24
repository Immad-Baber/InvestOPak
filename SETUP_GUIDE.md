# InvestOPak — Team Deployment & Setup Guide

This guide ensures that **any team member or evaluator** can clone InvestOPak, configure their environment in one step, and run all forecasting, fundamental, and machine learning modules without relying on any specific machine paths or usernames.

---

## 1. System Requirements

* **Operating System:** Windows 10/11, macOS, or Linux (Ubuntu 20.04+).
* **Python Version:** Python **3.9 to 3.14** (64-bit recommended).
* **Git:** Installed and available in your terminal path.
* **Database (Optional):** PostgreSQL 14+ (if PostgreSQL is not installed or offline, InvestOPak **automatically falls back to high-performance local Parquet zero-lookahead Point-in-Time data** with 2,263 verified quarterly statements across 154 PSX stocks).

---

## 2. Quick-Start (3 Simple Steps)

### Step 1: Clone the Repository
```bash
git clone https://github.com/Immad-Baber/InvestOPak.git
cd InvestOPak
```

### Step 2: Run the Automated Setup Script
Run our self-contained, one-command verification and setup script:
```bash
python setup_environment.py
```
This script automatically:
1. Validates Python version compatibility.
2. Checks and installs any missing dependencies (`fastapi`, `uvicorn`, `pandas`, `scikit-learn`, `joblib`, `reportlab`, etc.).
3. Verifies all 3 candidate multi-horizon model checkpoints (`candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`) and the production baseline model (`investopak_production_models.pkl`, SHA-256: `703a64b1...`).
4. Verifies historical stock datasets (537 PSX equities) and news sentiment corpus.
5. Seeds the database or validates the local Parquet point-in-time fundamentals engine.
6. Runs a full system health audit.

### Step 3: Launch the Server
```bash
cd InvestOPak
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
You will see the startup confirmation:
```text
InvestOPak: Production Decision Support Router mounted successfully (Shadow Mode).
InvestOPak: Candidate Model Registry Router mounted successfully.
INFO: Uvicorn running on http://127.0.0.1:8000
```

---

## 3. Web Interfaces & Features

Once the server is running, open any browser and explore:

| Module | URL | Description |
| :--- | :--- | :--- |
| **Stock Forecasting Lab** | `http://127.0.0.1:8000/forecasting-lab.html` | Point-in-time 5D, 10D, and 20D multi-horizon real model inference, interactive candlestick chart with crosshair session inspector, explainability breakdown, HMM regime, FinBERT sentiment, and PIT fundamentals. |
| **Stock Details Page** | `http://127.0.0.1:8000/stock-details.html?ticker=OGDC` | Stock overview with live quotes, SHAP game-theoretic factor attributions, and the new Fundamental Health & PIT Ratios Card. |
| **System Health Diagnostics** | `http://127.0.0.1:8000/api/system/health` | Comprehensive diagnostic endpoint reporting live database status, model checkpoints, dataset counts, and API router availability. |
| **Institutional PDF Export** | `http://127.0.0.1:8000/api/v2/forecasting-lab/export-pdf/OGDC` | Downloadable institutional executive briefing PDF report generated on-the-fly. |

---

## 4. Running the Portability Verification Suite

To verify that all 15 project requirements and portability constraints pass on your machine, run:
```bash
python test_cross_machine_portability.py
```
Expected output:
```text
========================================================
  FINAL SUMMARY: 16/16 PORTABILITY TESTS PASSED
========================================================
```

---

## 5. Troubleshooting & FAQ

#### Q: I get `Forecasting Lab Error: Not Found` on my machine.
**A:** This happens if the backend server was started from an outdated commit before dynamic path resolution was added. Simply run `git pull`, restart uvicorn, and refresh your browser (`Ctrl + F5`). The updated backend includes fail-safe diagnostic fallback routes so errors are always descriptive.

#### Q: Why are some dates missing between candles on the chart?
**A:** The Pakistan Stock Exchange (PSX) is open Monday through Friday and closed on weekends and national holidays. Candlestick charts strictly plot trading sessions. Furthermore, TradingView Lightweight Charts spaces out bottom date labels to prevent text overlap; hover your cursor over any candle to see the exact date, open, high, low, close, and volume in the interactive crosshair tooltip.

#### Q: Do I need to install or run PostgreSQL?
**A:** No. PostgreSQL is fully supported for production deployments, but if PostgreSQL is not running locally, InvestOPak automatically falls back to its built-in local Parquet Point-in-Time financial statements panel with zero degradation in prediction or explainability quality.
