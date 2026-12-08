# 12 — Reproducibility Guide

## 1. Environment & Dependencies
```powershell
# Recommended canonical Python 3.12.10 environment
pip install -r InvestOPak/requirements-pinned.txt
# Copy .env.example to InvestOPak/.env and populate credentials (never commit .env)
```
**Required Environment Variables (`InvestOPak/.env.example`, values redacted):**
`DATABASE_URL`, `PYPSX_API_KEY_ID`, `PYPSX_API_SECRET_KEY`, `INVESTOPAK_DEBUG_QUOTES`, optional `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `EMBEDDING_DIMENSION`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`.

## 2. Running Backend, Frontend & Tests
```powershell
cd InvestOPak
# Start FastAPI + static frontend
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Run automated tests
python -m pytest tests/ -q

# Reproduce all candidate & production benchmarks
python reproduce_all.py
```
**URLs:** `http://127.0.0.1:8000/dashboard.html`, `http://127.0.0.1:8000/forecasting-lab.html`, `http://127.0.0.1:8000/pattern-terminal.html`, `http://127.0.0.1:8000/login.html`.
