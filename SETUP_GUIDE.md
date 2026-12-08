# InvestOPak — Setup & Reproducibility Guide (Windows & Linux)

## 1. Environment Requirements
- **Python**: `3.10+` (verified on Python `3.14.7`)
- **Database (optional for core inference, required for Postgres tests)**: PostgreSQL 14+

### Windows Setup
```powershell
git clone https://github.com/Immad-Baber/PSX-prototype-.git
cd PSX-prototype-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r InvestOPak\requirements.txt
# For exact tested versions: pip install -r InvestOPak\requirements-pinned.txt
copy .env.example .env
```

### Linux / macOS Setup
```bash
git clone https://github.com/Immad-Baber/PSX-prototype-.git
cd PSX-prototype-
python3 -m venv .venv
source .venv/bin/activate
pip install -r InvestOPak/requirements.txt
cp .env.example .env
```

---

## 2. Reproduce All Models, Benchmarks, and Tests from Scratch
All paths are repository-relative (`REPO_ROOT`), and random seeds (`42`) are fixed:
```bash
python InvestOPak/reproduce_all.py
```

Individual commands:
1. **Train & OOS-Calibrate 5D / 10D / 20D Models (`purged_v3`)**:
   ```bash
   python investopak_fusion_research/train_purged_v3_models.py
   ```
2. **Retrain Full-Universe Legacy `ml_engine` Bundle**:
   ```bash
   cd InvestOPak && python -c "from backend.ml_engine import train_production_models; print(train_production_models(save_to_disk=True))"
   ```
3. **20D Binary Threshold Sensitivity Study (`0%, ±1%..±5%`)**:
   ```bash
   python investopak_fusion_research/eval_20d_threshold_sensitivity.py
   ```
4. **Leakage & Prefix-Invariance Audit**:
   ```bash
   python InvestOPak/evaluation/technical_model_benchmark.py
   ```
5. **Run Full Test Suite & Portability Suite**:
   ```bash
   cd InvestOPak && python -m pytest tests -v --tb=short
   cd .. && python tests/test_cross_machine_portability.py
   ```

---

## 3. Launch Live Application
```bash
cd InvestOPak
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/forecasting-lab.html` or `http://127.0.0.1:8000/stock-details.html?ticker=OGDC`.
