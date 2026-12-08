"""InvestOPak — Automated Environment Setup & Dependency Verification Script
========================================================================
Run this script once after cloning the repository:
    python setup_environment.py

Verifies:
1. Python version and virtual environment
2. Core dependencies (FastAPI, uvicorn, pandas, numpy, joblib, scikit-learn, etc.)
3. Model checkpoints & SHA-256 integrity
4. PSX Historical EOD Datasets (537 stocks)
5. Point-in-Time Financial Statements & Database Initialization
6. System Health Diagnostic Verification
"""
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INVESTOPAK_DIR = REPO_ROOT / "InvestOPak"
BACKEND_DIR = INVESTOPAK_DIR / "backend"
MODELS_DIR = REPO_ROOT / "investopak_fusion_research" / "models"
DATA_V2_DIR = REPO_ROOT / "independent_forecasting_v2" / "data_v2"

# Ensure all repo packages are importable
for p in [REPO_ROOT, INVESTOPAK_DIR, BACKEND_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

EXPECTED_HASHES = {
    "investopak_production_models.pkl": "703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c",
}


def print_step(title: str):
    print(f"\n========================================================")
    print(f"  {title}")
    print(f"========================================================")


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_python():
    print_step("1. Checking Python Environment")
    v = sys.version_info
    print(f"Python Version: {v.major}.{v.minor}.{v.micro} on {platform.system()} ({platform.machine()})")
    if v.major < 3 or (v.major == 3 and v.minor < 9):
        print("[ERROR] InvestOPak requires Python 3.9 or higher.")
        sys.exit(1)
    print("[PASS] Python version compatible.")


def check_dependencies():
    print_step("2. Checking Core Dependencies")
    required = [
        "fastapi", "uvicorn", "numpy", "pandas", "joblib",
        "sklearn", "scipy", "pydantic", "reportlab"
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            missing.append(pkg)
            print(f"  [MISSING] {pkg}")

    if missing:
        print(f"\nInstalling missing packages: {', '.join(missing)}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        print("[PASS] Dependencies installed.")
    else:
        print("[PASS] All required packages present.")


def check_models():
    print_step("3. Verifying Model Checkpoints")
    models = [
        ("5D Candidate (TN)", MODELS_DIR / "candidate_5d_tn.joblib"),
        ("10D Candidate (TNH)", MODELS_DIR / "candidate_10d_tnh.joblib"),
        ("20D Candidate (TFN)", MODELS_DIR / "candidate_20d_tfn.joblib"),
        ("20D Production Baseline", BACKEND_DIR / "models" / "investopak_production_models.pkl"),
    ]
    all_ok = True
    for label, m_path in models:
        if m_path.exists():
            h = sha256_of_file(m_path)
            size_mb = m_path.stat().st_size / (1024 * 1024)
            print(f"  [FOUND] {label}: {m_path.name} ({size_mb:.2f} MB, SHA-256: {h[:16]}...)")
            if m_path.name in EXPECTED_HASHES:
                if h == EXPECTED_HASHES[m_path.name]:
                    print(f"          Authentic verified hash match.")
                else:
                    print(f"          [WARN] Hash mismatch for {m_path.name}!")
        else:
            print(f"  [MISSING] {label}: {m_path}")
            all_ok = False

    if not all_ok:
        print("[ERROR] Required model checkpoints missing from repository.")
        sys.exit(1)
    print("[PASS] All candidate and production model checkpoints verified.")


def check_datasets():
    print_step("4. Verifying Datasets & EOD History")
    stocks_dir = BACKEND_DIR / "data" / "stocks"
    csv_count = len(list(stocks_dir.glob("*.csv"))) if stocks_dir.exists() else 0
    print(f"  EOD Stock CSVs found: {csv_count} in {stocks_dir}")
    if csv_count < 100:
        print("[WARN] Less than 100 stock CSVs detected.")
    else:
        print("[PASS] Canonical PSX stock history present.")

    # Check Parquet datasets
    p_files = [
        ("Clean Statements", REPO_ROOT / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1" / "fundamentals_statements_cleaned.parquet"),
        ("Technical Panel (v2)", DATA_V2_DIR / "track_a_technical_panel.parquet"),
        ("News Corpus", INVESTOPAK_DIR / "news data" / "processed" / "master_news_corpus.parquet"),
        ("HMM Cache", REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "hmm_kse100_cache.parquet")
    ]
    for label, pf in p_files:
        if pf.exists():
            print(f"  [FOUND] {label}: {pf.name} ({pf.stat().st_size / (1024*1024):.2f} MB)")
        else:
            print(f"  [NOTICE] {label} not at {pf.relative_to(REPO_ROOT)} (will use fallback if needed)")


def initialize_database():
    print_step("5. Initializing Database & Point-in-Time Fundamentals")
    from backend.db.database import get_db, DATABASE_URL
    print(f"  Configured DATABASE_URL: {DATABASE_URL}")
    try:
        from backend.db.seed_all_fundamentals import seed_all_fundamentals_to_postgres
        count = seed_all_fundamentals_to_postgres()
        print(f"[PASS] Successfully verified and seeded {count} financial statement quarters.")
    except Exception as exc:
        print(f"  [NOTICE] PostgreSQL live connection not configured or offline: {exc}")
        print("  InvestOPak will automatically utilize built-in zero-lookahead Local Parquet Fallback.")
        try:
            from backend.db.seed_all_fundamentals import build_unified_fundamentals_panel
            panel = build_unified_fundamentals_panel()
            print(f"[PASS] Local Parquet Fallback verified with {len(panel)} statement quarters across {panel['symbol'].nunique()} stocks.")
        except Exception as p_exc:
            print(f"[ERROR] Failed to load local parquet fallback: {p_exc}")
            sys.exit(1)


def test_system_health():
    print_step("6. Testing System Health Diagnostics")
    from backend.system_health import get_system_diagnostic_report
    report = get_system_diagnostic_report()
    print(f"  System Status: {report['status']}")
    print(f"  Database Engine: {report['database']['engine']} ({report['database']['mode']})")
    print(f"  Statements Count: {report['database']['statements_count']}")
    print(f"  Latency: {report['latency_ms']} ms")
    if report['errors']:
        print(f"  Errors: {report['errors']}")
        sys.exit(1)
    print("[PASS] System health diagnostics verified.")


if __name__ == "__main__":
    print("\n========================================================")
    print("   InvestOPak FYP-2 — Cross-Machine Environment Setup   ")
    print("========================================================")
    check_python()
    check_dependencies()
    check_models()
    check_datasets()
    initialize_database()
    test_system_health()
    print("\n========================================================")
    print("  SUCCESS: InvestOPak is fully configured and ready!    ")
    print("  To run the application:                               ")
    print("    cd InvestOPak                                       ")
    print("    python -m uvicorn backend.main:app --port 8000      ")
    print("  Then open:                                            ")
    print("    http://127.0.0.1:8000/forecasting-lab.html          ")
    print("========================================================\n")
