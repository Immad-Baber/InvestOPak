# Technical Engine Runbook

## 1. Environment

From the repository root, create and activate a virtual environment, then install the backend dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The HMM modules require `hmmlearn`. The environment used to prepare this implementation had no network/package index access, so HMM execution could not be verified here.

## 2. Start and inspect

```bash
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/technical-engine.html`. API inventory is available at `/api/engine/status`, artifacts at `/api/engine/artifacts`, and health at `/api/health`.

## 3. Recommended validation sequence

```bash
python -m pytest -q
python -m backend.check_data
python -m backend.model_selection --ticker PSX:LUCK --states 2 3 4
python -m backend.eval_regime --ticker PSX:LUCK --years 5 --step 20 --horizon 20 --log
python -m backend.ga --ticker PSX:LUCK --generations 20 --pop 30 --seed 42
```

The example ticker is present in the supplied merged PSX data. Use the exact symbol spelling returned by `/api/stocks`.

## 4. Artifacts

- `docs/data_quality_report.md`: observed data coverage and quality flags.
- `docs/hmm_state_selection.md`: AIC/BIC values after the state-selection command runs.
- `docs/eval_regime/TICKER.json`: walk-forward outcomes and baseline metrics.
- `docs/ga_results/TICKER.json`: GA history, holdout comparisons and verdict.
- `docs/IMPLEMENTATION_STATUS.md`: implementation versus validation status.

## 5. Important interpretation rules

- Do not present the GA as successful merely because its training score is high.
- Do not describe in-sample HMM labels as an out-of-sample forecast.
- Inspect extreme daily returns and corporate-action adjustments before relying on backtest metrics.
- Keep the original database backed up before first launch against a real user database.
