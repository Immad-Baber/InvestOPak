# Local repository placement map

Merge the completed archive into your existing `InvestGen-Landing` repository. These are the additions/modified files and their intended paths:

```text
backend/
  data_loader.py       # modified: safe empty partitions / quality reporting
  regime.py            # modified: detect(..., asof=...) and safe data-signature cache
  storage.py           # modified: hit/source migration and source-aware identity
  main.py              # modified: engine status and artifact endpoints
  backtest.py          # new
  eval_regime.py       # new
  model_selection.py   # new
  ga.py                # expanded GA across eight indicator families
css/technical-engine.css
js/technical-engine.js
technical-engine.html
tests/
  test_backtest.py
  test_eval_regime.py
  test_ga.py
  test_indicators.py
  test_regime.py
  test_storage.py
docs/
  ARCHITECTURE_DECISIONS.md
  IMPLEMENTATION_STATUS.md
  TECHNICAL_ENGINE_RUNBOOK.md
  data_quality_report.md
  data_quality_summary.json
  hmm_state_selection.md
  GA_INDICATOR_OPTIMISATION.md
  ga_results/LUCK.json
```

The archive includes the complete project tree, so extract it into a new directory first and diff/merge with your local repo instead of overwriting uncommitted work. Keep the original `screener-demo.html` unchanged. Back up any existing `backend/investopak.db` before first launch because the store performs an additive migration.
