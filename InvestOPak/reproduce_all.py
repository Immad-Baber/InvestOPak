"""
Master Reproducibility Workflow for InvestOPak FYP1 Quantitative Analysis Engine.

Run from the repository root (`python InvestOPak/reproduce_all.py`) on Windows or Linux
with zero external/hardcoded machine paths.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
INVESTOPAK_DIR = REPO_ROOT / "InvestOPak"


def run_step(cmd: list[str], cwd: Path, label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd), check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {res.returncode}")


def main() -> None:
    py = sys.executable
    # 1. Verify environment & portable config
    print(f"Python: {sys.version}")
    print(f"Repo Root: {REPO_ROOT}")

    # 2. Train & OOS-calibrate canonical 5D / 10D / 20D purged_v3 models
    run_step(
        [py, str(REPO_ROOT / "investopak_fusion_research" / "train_purged_v3_models.py")],
        REPO_ROOT,
        "Train & Calibrate purged_v3 5D/10D/20D Models",
    )

    # 3. Retrain legacy ml_engine production bundle across full eligible PSX universe
    run_step(
        [py, "-c", "from backend.ml_engine import train_production_models; print(train_production_models(save_to_disk=True))"],
        INVESTOPAK_DIR,
        "Retrain ml_engine Full-Universe Production Model",
    )

    # 4. Run 20D threshold sensitivity study
    run_step(
        [py, str(REPO_ROOT / "investopak_fusion_research" / "eval_20d_threshold_sensitivity.py")],
        REPO_ROOT,
        "Run 20D Binary Threshold Sensitivity Study",
    )

    # 5. Run pytest suite
    run_step(
        [py, "-m", "pytest", "tests", "-v", "--tb=short"],
        INVESTOPAK_DIR,
        "Run Full Regression & Quantitative Test Suite",
    )


if __name__ == "__main__":
    main()
