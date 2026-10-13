# Manahil fix pack (for repo PSX-prototype-_5)

Copy these files into `InvestGen-Landing/`, keeping the same folders:

- `backend/data_loader.py`   merges the PSX: and plain symbols correctly, stitches yearly files, caches the result on disk
- `backend/check_data.py`    summary on screen, full report with `--report`, filters (`--prefix`, `--active-since`, `--min-rows`, `--only`)
- `backend/config.py`        your config plus the new settings (prefix, thresholds, cache switch, DOCS_DIR)
- `tests/test_data_loader.py` 21 tests (the one test file from your PDF that was missing)
- `requirements-dev.txt`     pytest and httpx (test_api needs httpx)

Then: `python -m pip install -r backend/requirements.txt -r requirements-dev.txt` and `python -m pytest -q`.
Expected on the v5 repo: 53 passed. The first data load builds the cache (about a minute); later loads take about 3 seconds.
