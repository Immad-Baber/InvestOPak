"""InvestOPak FYP-2 — Agent 2: Evidence & Document RAG Agent
============================================================
Performs genuine document retrieval across the 40,430 PSX financial news corpus:
  1. Filters by ticker entity and enforces strict temporal causality (published_at <= current_date).
  2. Computes TF-IDF vector similarity over headlines, summaries, and financial context.
  3. Retrieves top-K cited articles with publisher, date, headline, URL, and sentiment score.
  4. Returns grounded textual evidence and historical outcome distributions.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_THIS_FILE = Path(__file__).resolve()
_BACKEND_DIR = _THIS_FILE.parent.parent
_REPO_ROOT = _THIS_FILE.parent.parent.parent.parent
if not (_REPO_ROOT / "psx all data").exists():
    _REPO_ROOT = _THIS_FILE.parent.parent.parent

_LOCAL_CORPUS = _BACKEND_DIR / "data" / "master_news_corpus.parquet"
if _LOCAL_CORPUS.exists():
    CORPUS_PATH = _LOCAL_CORPUS
else:
    CORPUS_PATH = _REPO_ROOT / "psx all data" / "7_news_and_sentiment" / "master_news_corpus.parquet"

_NEWS_CACHE: Optional[pd.DataFrame] = None


def _get_news_corpus() -> pd.DataFrame:
    global _NEWS_CACHE
    if _NEWS_CACHE is None:
        if CORPUS_PATH.exists():
            df = pd.read_parquet(
                CORPUS_PATH,
                columns=[
                    "news_id", "source", "published_at", "headline", "summary",
                    "url", "tickers", "relevance_score", "sentiment_score",
                    "sentiment_label", "sentiment_confidence"
                ]
            )
            df["_dt"] = pd.to_datetime(df["published_at"], errors="coerce")
            _NEWS_CACHE = df
        else:
            _NEWS_CACHE = pd.DataFrame()
    return _NEWS_CACHE


class HistoricalEvidenceRAGAgent:
    """Agent 2: Retrieves real historical financial news citations and analog cases."""

    def __init__(self, name: str = "EvidenceDocumentRAGAgent"):
        self.name = name

    def retrieve_news_evidence(
        self,
        ticker: str,
        query: str = "",
        as_of_date: str = "2026-11-20",
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Retrieve authentic news articles with citations and strict temporal filtering."""
        df_news = _get_news_corpus()
        if df_news.empty:
            return []

        ticker_upper = ticker.upper()
        cutoff_dt = pd.to_datetime(as_of_date)

        # 1. Temporal and ticker filtering
        mask = (df_news["_dt"] <= cutoff_dt) & df_news["tickers"].fillna("").str.contains(ticker_upper, regex=False)
        matched = df_news[mask].copy()

        if len(matched) == 0:
            # Fallback to broader market/sector news if ticker specific is sparse
            mask_mkt = (df_news["_dt"] <= cutoff_dt)
            matched = df_news[mask_mkt].copy()

        if len(matched) == 0:
            return []

        # 2. Vector search if query is provided, else most recent relevant
        if query and len(matched) > top_k:
            docs = (matched["headline"].fillna("") + " " + matched["summary"].fillna("")).tolist()
            try:
                vec = TfidfVectorizer(max_features=5000, stop_words="english")
                X = vec.fit_transform(docs)
                q_vec = vec.transform([f"{ticker_upper} {query}"])
                sims = cosine_similarity(q_vec, X)[0]
                matched["similarity"] = sims
                matched = matched.sort_values("similarity", ascending=False)
            except Exception:
                matched = matched.sort_values("_dt", ascending=False)
        else:
            matched = matched.sort_values("_dt", ascending=False)

        top_rows = matched.head(top_k)
        citations = []
        for _, r in top_rows.iterrows():
            citations.append({
                "news_id": str(r.get("news_id", "")),
                "source": str(r.get("source", "PSX Financial News")),
                "published_at": str(r.get("published_at", ""))[:19],
                "headline": str(r.get("headline", "")).strip(),
                "summary_snippet": str(r.get("summary", ""))[:200].strip() + "...",
                "url": str(r.get("url", "")),
                "sentiment_label": str(r.get("sentiment_label", "Neutral")),
                "sentiment_score": round(float(r.get("sentiment_score", 0.0)), 3),
                "relevance_score": round(float(r.get("relevance_score", 1.0)), 2),
            })
        return citations

    def retrieve_similar_cases(
        self,
        ticker: str,
        df: pd.DataFrame,
        current_regime: str,
        horizon_days: int = 10,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """Find past historical dates with similar momentum and empirical return distribution."""
        if df is None or len(df) < 60:
            return {
                "agent": self.name,
                "ticker": ticker.upper(),
                "status": "INSUFFICIENT_DATA",
                "analog_cases": [],
                "empirical_win_rate_pct": 50.0,
                "mean_forward_return_pct": 0.0,
            }

        close = df["close"]
        ret_5d = float((close.iloc[-1] / close.iloc[-6]) - 1.0) if len(close) > 5 else 0.0
        ret_20d = float((close.iloc[-1] / close.iloc[-21]) - 1.0) if len(close) > 20 else 0.0

        hist_df = df.iloc[:-30].copy() if len(df) > 60 else df.iloc[:-10].copy()
        if len(hist_df) < 30:
            return {
                "agent": self.name,
                "ticker": ticker.upper(),
                "status": "INSUFFICIENT_HISTORY",
                "analog_cases": [],
                "empirical_win_rate_pct": 50.0,
                "mean_forward_return_pct": 0.0,
            }

        hist_close = hist_df["close"]
        hist_ret_5 = (hist_close / hist_close.shift(5) - 1.0).fillna(0.0)
        hist_ret_20 = (hist_close / hist_close.shift(20) - 1.0).fillna(0.0)

        dist = np.sqrt((hist_ret_5 - ret_5d) ** 2 + (hist_ret_20 - ret_20d) ** 2)
        top_indices = dist.nsmallest(top_k).index

        cases = []
        forward_returns = []

        for idx in top_indices:
            pos = df.index.get_loc(idx)
            if pos + horizon_days < len(df):
                fwd_ret = float((df["close"].iloc[pos + horizon_days] / df["close"].iloc[pos]) - 1.0)
                forward_returns.append(fwd_ret)
                cases.append({
                    "date": str(df.index[pos])[:10] if hasattr(df.index[pos], 'strftime') else str(df.iloc[pos].get("date", idx))[:10],
                    "historical_close": round(float(df["close"].iloc[pos]), 2),
                    "forward_horizon_days": horizon_days,
                    "actual_forward_return_pct": round(fwd_ret * 100.0, 2),
                    "similarity_score": round(float(1.0 / (1.0 + dist.loc[idx])), 3)
                })

        win_count = sum(1 for r in forward_returns if r > 0.025)
        win_rate = (win_count / len(forward_returns) * 100.0) if forward_returns else 50.0
        mean_ret = (float(np.mean(forward_returns)) * 100.0) if forward_returns else 0.0

        return {
            "agent": self.name,
            "ticker": ticker.upper(),
            "status": "SUCCESS",
            "current_regime": current_regime,
            "analog_cases_count": len(cases),
            "analog_cases": cases,
            "empirical_win_rate_pct": round(win_rate, 2),
            "mean_forward_return_pct": round(mean_ret, 2),
        }


rag_agent = HistoricalEvidenceRAGAgent()
