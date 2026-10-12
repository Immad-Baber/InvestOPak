# Test and runtime verification record

Prepared in an offline execution environment on 2026-10-12.

```text
python -m pytest -q
13 passed, 3 skipped
```

The three skipped tests require `hmmlearn`: as-of/future-invariance, deterministic HMM repeatability, and synthetic three-regime recovery. They are included and will run after installing `backend/requirements.txt` in a network-enabled local Python environment.

Additional checks:

- `python -m compileall -q backend tests` — passed.
- `node --check js/technical-engine.js` — passed.
- FastAPI smoke checks — `/api/health`, `/api/engine/status`, `/api/engine/artifacts`, and `/technical-engine.html` returned HTTP 200.
- SQLite migration test — passed; legacy prediction retained and same ticker/date accepts a separate walk-forward source row.
- GA real-data run — 8 generations, population 10, seed 42, ticker `LUCK`; saved to `docs/ga_results/LUCK.json`. It beat the fixed presets on test return but did not beat buy-and-hold. The local LUCK series ends in 2015.
- HMM state-selection and walk-forward commands were not run because `hmmlearn` is unavailable in this offline environment. No corresponding results were fabricated.
