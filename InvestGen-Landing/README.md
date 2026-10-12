# InvestOPak

Static frontend and modular FastAPI backend for PSX technical analysis and market-regime research.

## Technical engine workspace

Start the backend from the repository root:

```bash
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/technical-engine.html` for the live implementation inventory, data readiness, runbook and generated artifact index.

## Validation

```bash
python -m pytest -q
python -m backend.check_data
python -m backend.model_selection --ticker LUCK --states 2 3 4
python -m backend.eval_regime --ticker LUCK --years 5 --step 20 --horizon 20 --log
python -m backend.ga --ticker LUCK --generations 8 --pop 10 --seed 42
```

The root `requirements.txt` installs the complete API, numerical, HMM and test stack. The HMM commands require `hmmlearn`. HMM execution was not possible in the offline environment used to prepare this change, so the BIC/AIC and walk-forward outputs are intentionally not fabricated. The GA command does not depend on HMM and a real PSX:LUCK holdout report is included under `docs/ga_results/`.

## Key docs

- `docs/IMPLEMENTATION_STATUS.md` — code status vs validated status.
- `docs/TECHNICAL_ENGINE_RUNBOOK.md` — environment and run instructions.
- `docs/ARCHITECTURE_DECISIONS.md` — architecture decisions.
- `docs/data_quality_report.md` — audit of supplied price data.
- `docs/hmm_state_selection.md` — state-count evaluation instructions and honest blocker status.
- `docs/ga_results/LUCK.json` — seeded GA output with chronological holdout.

Research outputs are not investment advice. Historical backtests do not establish future performance.

- `docs/GA_INDICATOR_OPTIMISATION.md` — GA search and validation design.
