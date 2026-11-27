# Main InvestOPak Integration Guide (Non-Invasive)

Per the strict Module 2 isolation policy, **zero files outside `module 2 news sentiment analysis/` were modified**.
When you are ready to connect Module 2 to the main InvestOPak platform, apply the read-only adapter snippets below.

---

## 1. Mount Module 2 Router into Main InvestOPak FastAPI Backend

In `InvestOPak/backend/main.py` (when ready to integrate):

```python
import sys
from pathlib import Path

MODULE2_ROOT = Path(__file__).resolve().parents[2] / "module 2 news sentiment analysis"
if str(MODULE2_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE2_ROOT))

from api.router import router as module2_news_router

app.include_router(module2_news_router)
```

Or run Module 2 as an independent microservice on port `8002` and proxy `/api/module2/*`:

```powershell
python -m uvicorn api.app:app --app-dir "module 2 news sentiment analysis" --host 0.0.0.0 --port 8002
```

---

## 2. Consuming Features in the Future Stock Prediction Engine & Screener

Load point-in-time aggregated company sentiment (guaranteed `publication_timestamp <= as_of`, zero future leakage):

```python
import requests

resp = requests.get(
    "http://localhost:8002/api/module2/sentiment/OGDC",
    params={"as_of": "2026-10-15T15:30:00+05:00"},
    timeout=10,
).json()

agg = resp["aggregation"]
w7 = agg["windows"]["7d"]
w30 = agg["windows"]["30d"]

features_for_model = {
    "news_pos_ratio_7d": w7["positive_ratio"],
    "news_neg_ratio_7d": w7["negative_ratio"],
    "news_net_sentiment_7d": w7["net_sentiment_score"],
    "news_volume_7d": w7["unique_cluster_count"],
    "news_net_sentiment_30d": w30["net_sentiment_score"],
    "news_sentiment_trend_7d_30d": agg["sentiment_trend_7d_vs_30d"],
    "recent_event_counts": agg["aggregation_rules"]["recent_30d_event_counts"],
}
```

---

## 3. Consuming Structured Evidence in RAG & Disconfirmation Agent

Every processed article record in `artifacts/processed_data/processed_articles.jsonl` exposes:
- `article_id`, `original_url`, `publication_timestamp`, `source`
- `clean_headline`, `text_coverage` (`FULL_TEXT` / `HEADLINE_AND_SUMMARY` / `HEADLINE_ONLY`)
- `companies` (with `ticker`, `relevance`, `confidence`, `evidence_span`)
- `event_types` and `events`
- `evidence.supporting_excerpts` and `evidence.risk_or_opposing_excerpts`

In addition, `GET /api/module2/sentiment/{ticker}` always returns `aggregation.opposing_evidence`, preserving negative/risk articles even when overall sentiment is positive so the **Disconfirmation Agent** never loses contradictory evidence.
