# InvestOPak — FYP Production Repository

InvestOPak is an AI-assisted investment decision-support and quantitative forecasting platform for the Pakistan Stock Exchange (PSX).

---

## Repository Structure

- [`InvestOPak/`](InvestOPak/): Authoritative consolidated application (FastAPI backend, trained models, parquets, web frontend).
- [`InvestOPak/scripts/setup_environment.py`](InvestOPak/scripts/setup_environment.py): Automated setup script for zero-dependency cross-machine initialization.
- [`tests/test_cross_machine_portability.py`](tests/test_cross_machine_portability.py): Automated 14-point portability and deployment verification test suite.
- [`docs/reports/MODEL_DISCREPANCY_RECONCILIATION.md`](docs/reports/MODEL_DISCREPANCY_RECONCILIATION.md): Complete forensic analysis of historical research discrepancies, 52 vs 60 feature schemas, and statistical methodology.
- [`docs/reports/POST_CLEANUP_VERIFICATION.md`](docs/reports/POST_CLEANUP_VERIFICATION.md): Comprehensive pre vs post-cleanup regression audit and fresh-clone validation results.
- [`docs/reports/BACKUP_INVENTORY.json`](docs/reports/BACKUP_INVENTORY.json): Cryptographic SHA-256 checksum inventory for critical models and data panels.

---

## Quick Start

```bash
# 1. Automated environment setup
python InvestOPak/scripts/setup_environment.py --quick

# 2. Run cross-machine portability verification
python tests/test_cross_machine_portability.py

# 3. Launch application server
cd InvestOPak
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Access the **Forecasting Lab** at: [http://localhost:8000/forecasting-lab.html](http://localhost:8000/forecasting-lab.html)
Access **System Health** at: [http://localhost:8000/api/system/health](http://localhost:8000/api/system/health)
