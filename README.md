# InvestOPak — FYP Production Repository

InvestOPak is an AI-assisted investment decision-support and quantitative forecasting platform for the Pakistan Stock Exchange (PSX).

---

## Repository Structure

- [`InvestOPak/`](InvestOPak/): Authoritative consolidated application (FastAPI backend, trained models, parquets, web frontend).
- [`setup_environment.py`](setup_environment.py): Automated setup script for zero-dependency cross-machine initialization.
- [`test_cross_machine_portability.py`](test_cross_machine_portability.py): Automated 14-point portability and deployment verification test suite.
- [`MODEL_DISCREPANCY_RECONCILIATION.md`](MODEL_DISCREPANCY_RECONCILIATION.md): Complete forensic analysis of historical research discrepancies, 52 vs 60 feature schemas, and statistical methodology.
- [`POST_CLEANUP_VERIFICATION.md`](POST_CLEANUP_VERIFICATION.md): Comprehensive pre vs post-cleanup regression audit and fresh-clone validation results.
- [`RESTORATION_INSTRUCTIONS.md`](RESTORATION_INSTRUCTIONS.md): Recovery and restoration instructions for the 29 archived research implementations.
- [`BACKUP_INVENTORY.json`](BACKUP_INVENTORY.json): Cryptographic SHA-256 checksum inventory for critical models and data panels.

---

## Quick Start

```bash
# 1. Automated environment setup
python setup_environment.py --quick

# 2. Run cross-machine portability verification
python test_cross_machine_portability.py

# 3. Launch application server
cd InvestOPak
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Access the **Forecasting Lab** at: [http://localhost:8000/forecasting-lab.html](http://localhost:8000/forecasting-lab.html)
Access **System Health** at: [http://localhost:8000/api/system/health](http://localhost:8000/api/system/health)
