"""Build the corrected news feature panel (track_c_news_panel_v2.parquet) for forecasting.

Fixes (review items 2, 7, 17, 24, 28, 30):
  * Uses the REGENERATED company-article links (entity_linking/regenerate_mappings.py); the old
    panel linked 166 articles to SYS where the corrected linker finds 4.
  * Separate COMPANY, SECTOR and MARKET features. Non-financial articles (sport, weather, crime) are
    excluded, so they no longer dilute market sentiment.
  * News is joined on the stock actually trading that day (effective_ticker), so FFBL's history
    no longer receives FFC's news (and vice versa).
  * Timing follows PSX trading hours. A row for trading day t is a prediction made at the CLOSE of
    t (targets run close t -> close t+h). An article is usable on day t only if it was published on
    or before t and, on day t itself, before ACTIONABLE_CUTOFF (30 minutes before the 15:30 close,
    so there is time to act at the closing price). Articles with only a DATE (no time) are treated
    as published after the cutoff and used from the NEXT trading day. Weekend/holiday news is used
    on the next trading day.
  * "No news" and "neutral news" are different: has_news flags and counts are always filled
    (0 = no news); sentiment columns are NaN when there is no news (never 0).
  * Recency (exponential decay, half-lives 3 and 10 trading days), intensity (mean |sentiment|),
    volume/novelty (counts vs 60-day baseline) and event-type counts for company news.

Sentiment per (article, target): the activated target-specific model
(module 2: sentiment/target_model.py) if present; otherwise the existing article-level FinBERT
score P(pos) - P(neg), matched by canonical URL. The source is written to the provenance file.

USAGE (from the InvestOPak folder)
    python -m scripts.news_pipeline.build_news_panel_v2
Output: backend/data/track_c_news_panel_v2.parquet + track_c_news_panel_v2_provenance.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INVESTOPAK = HERE.parents[1]
REPO = INVESTOPAK.parent
M2 = REPO / "module 2 news sentiment analysis"
M2_PROC = M2 / "artifacts" / "processed_data"
DATA = INVESTOPAK / "backend" / "data"
sys.path.insert(0, str(HERE))
from article_extraction import canonical_url  # noqa: E402

ACTIONABLE_CUTOFF = "15:00"          # PSX closes 15:30 PKT (check Friday hours if you trade Fridays)
WINDOWS = (1, 5, 20)                 # trading days, aligned with the forecast horizons
HALF_LIVES = (3, 10)                 # trading days for the recency-weighted sentiment
NOVELTY_BASE = 60                    # trading days of "normal" news volume
NEWS_TO_PANEL = {"ENGRO": "ENGROH"}  # linker ticker -> price-panel ticker when they differ
# module-2 sector names -> price-panel sector_canonical names
SECTOR_MAP: Dict[str, List[str]] = {
    "Oil & Gas Exploration & Marketing": ["Oil & Gas Exploration Companies", "Oil & Gas Marketing Companies"],
    "Inv. Banks / Inv. Cos. / Securities Cos.": ["Investment Banks & Securities"],
    "Textile Composite": ["Textile Composite", "Textile Spinning", "Textile Weaving"],
}
EVENT_GROUPS = {
    "earnings": {"EARNINGS_ANNOUNCEMENT", "PROFIT_INCREASE", "PROFIT_DECLINE", "DIVIDEND_ANNOUNCEMENT"},
    "corporate_action": {"MERGER_ACQUISITION", "DEBT_FINANCING", "CONTRACT_PROJECT"},
    "legal_regulatory": {"LITIGATION_LEGAL_RISK", "REGULATORY_DEVELOPMENT", "GOVERNMENT_POLICY"},
    "management": {"MANAGEMENT_CHANGE"},
}


# -----------------------------------------------------------------------------
# Timing
# -----------------------------------------------------------------------------

def trading_calendar(panel: pd.DataFrame) -> np.ndarray:
    d = panel.groupby("trading_date")["effective_ticker"].size()
    return np.sort(pd.to_datetime(d[d >= 3].index).to_numpy())          # days the market traded


def available_session(published_at: pd.Series, precision: pd.Series, calendar: np.ndarray) -> pd.Series:
    """First trading day whose CLOSE-time prediction may use the article (see module docstring)."""
    ts = pd.to_datetime(published_at.astype(str), errors="coerce", utc=True, format="mixed")
    ts = ts.dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    day = ts.dt.normalize()
    cutoff_h, cutoff_m = map(int, ACTIONABLE_CUTOFF.split(":"))
    before_cutoff = (precision.astype(str) == "DATETIME") & \
        ((ts.dt.hour * 60 + ts.dt.minute) < cutoff_h * 60 + cutoff_m)
    # same day allowed only if published before the cutoff AND that day is a trading day
    pos_same = np.searchsorted(calendar, day.to_numpy(), side="left")
    is_trading = (pos_same < len(calendar)) & (calendar[np.minimum(pos_same, len(calendar) - 1)] == day.to_numpy())
    pos_next = np.searchsorted(calendar, day.to_numpy(), side="right")      # strictly after the day
    pos = np.where(before_cutoff.to_numpy() & is_trading, pos_same, pos_next)
    out = pd.Series(pd.NaT, index=published_at.index, dtype="datetime64[ns]")
    ok = ts.notna().to_numpy() & (pos < len(calendar))
    out[ok] = calendar[pos[ok]]
    return out


# -----------------------------------------------------------------------------
# Sentiment per (article, target)
# -----------------------------------------------------------------------------

def article_sentiment(arts: pd.DataFrame) -> tuple:
    """Article-level FinBERT P(pos)-P(neg) from Module 2's scored corpus, matched by canonical URL."""
    p = pd.read_parquet(M2_PROC / "processed_articles.parquet",
                        columns=["original_url", "prob_positive", "prob_negative", "event_types_pipe"])
    p["cu"] = p["original_url"].map(canonical_url)
    p = p.drop_duplicates("cu")
    a = arts.assign(cu=arts["url"].map(canonical_url)).merge(p, on="cu", how="left")
    a["sent"] = a["prob_positive"] - a["prob_negative"]
    return a, "module2_article_level_finbert (P(pos)-P(neg), headline; target model not activated)"


def target_sentiment(links: pd.DataFrame, arts: pd.DataFrame, art_sent: pd.Series) -> tuple:
    """Company-target sentiment from the activated target model, else the article-level score."""
    try:
        sys.path.insert(0, str(M2))
        from sentiment.target_input import target_focused_text, target_label
        from sentiment.target_model import TargetSentimentModel
        model = TargetSentimentModel.load_active(M2 / "artifacts" / "models")
    except Exception:
        model = None
    if model is None:
        return links["article_id"].map(art_sent), "article_level_fallback"
    a = arts.set_index("article_id")
    texts = [target_focused_text(a.at[i, "headline"], f"{a.at[i, 'description']} {a.at[i, 'body']}", [m, t])[0]
             for i, m, t in zip(links["article_id"], links["matched_text"], links["ticker"])]
    return pd.Series(model.score([target_label(t) for t in links["ticker"]], texts), index=links.index), \
        f"target_model:{model.version}"


# -----------------------------------------------------------------------------
# Features
# -----------------------------------------------------------------------------

def _daily(events: pd.DataFrame, key: str, extra: List[str]) -> pd.DataFrame:
    """events: one row per (key, session, article) with sent and extra 0/1 columns."""
    e = events.assign(has_sent=events["sent"].notna(), abs_sent=events["sent"].abs(),
                      pos=(events["sent"] > 0.2).astype(float), neg=(events["sent"] < -0.2).astype(float))
    agg = {"n": ("sent", "size"), "n_sent": ("has_sent", "sum"), "s_sum": ("sent", "sum"),
           "abs_sum": ("abs_sent", "sum"), "pos": ("pos", "sum"), "neg": ("neg", "sum")}
    agg.update({c: (c, "sum") for c in extra})
    return e.groupby([key, "session"]).agg(**agg).reset_index()


def _rolling_block(daily: pd.DataFrame, key: str, calendar: np.ndarray, prefix: str, extra: List[str]) -> pd.DataFrame:
    """Per key: trading-day grid, then rolling counts / means / decays. Uses rows <= day only."""
    out = []
    cal = pd.DatetimeIndex(calendar)
    for k, g in daily.groupby(key):
        g = g.set_index("session").reindex(cal).fillna(0.0)
        f = pd.DataFrame(index=cal)
        for w in WINDOWS:
            n = g["n"].rolling(w, min_periods=1).sum()
            ns = g["n_sent"].rolling(w, min_periods=1).sum()
            f[f"{prefix}_count_{w}d"] = n
            f[f"{prefix}_has_news_{w}d"] = (n > 0).astype(float)
            if w > 1:
                f[f"{prefix}_sent_{w}d"] = (g["s_sum"].rolling(w, min_periods=1).sum() / ns).where(ns > 0)
        ns20 = g["n_sent"].rolling(20, min_periods=1).sum()
        f[f"{prefix}_sent_1d"] = (g["s_sum"] / g["n_sent"]).where(g["n_sent"] > 0)
        f[f"{prefix}_intensity_20d"] = (g["abs_sum"].rolling(20, min_periods=1).sum() / ns20).where(ns20 > 0)
        f[f"{prefix}_pos_share_20d"] = (g["pos"].rolling(20, min_periods=1).sum() / ns20).where(ns20 > 0)
        f[f"{prefix}_neg_share_20d"] = (g["neg"].rolling(20, min_periods=1).sum() / ns20).where(ns20 > 0)
        base = g["n"].rolling(NOVELTY_BASE, min_periods=1).sum() / NOVELTY_BASE * 5
        f[f"{prefix}_novelty_5v60"] = f[f"{prefix}_count_5d"] / (base + 1e-6)
        for hl in HALF_LIVES:
            a = 1 - 0.5 ** (1 / hl)
            num = g["s_sum"].ewm(alpha=a, adjust=False).mean()
            den = g["n_sent"].ewm(alpha=a, adjust=False).mean()
            f[f"{prefix}_sent_decay_hl{hl}"] = (num / den).where(den > 1e-3)
        last = pd.Series(np.where(g["n"].to_numpy() > 0, np.arange(len(g)), np.nan), index=cal).ffill()
        f[f"{prefix}_days_since_news"] = (np.arange(len(g)) - last).clip(upper=250)
        for c in extra:
            f[f"{prefix}_{c}_20d"] = g[c].rolling(20, min_periods=1).sum()
        f[key] = k
        out.append(f.rename_axis("trading_date").reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def build() -> tuple:
    panel = pd.read_parquet(DATA / "track_a_technical_panel.parquet",
                            columns=["effective_ticker", "trading_date", "sector_canonical"])
    panel["trading_date"] = pd.to_datetime(panel["trading_date"])
    calendar = trading_calendar(panel)

    arts = pd.read_parquet(M2_PROC / "articles_v2.parquet")
    links = pd.read_parquet(M2_PROC / "article_company_links_v2.parquet")
    arts, sent_source = article_sentiment(arts)
    arts["session"] = available_session(arts["published_at"], arts["published_at_precision"], calendar)
    arts = arts.dropna(subset=["session"])
    ev = arts["event_types_pipe"].fillna("").str.split("|")
    for g, types in EVENT_GROUPS.items():
        arts[f"evt_{g}"] = ev.map(lambda xs: float(any(x in types for x in xs)))
    extra = [f"evt_{g}" for g in EVENT_GROUPS]

    # MARKET: financial market-wide articles only
    mkt = arts[arts["scope"] == "MARKET_WIDE"].assign(mkt="MKT")
    mkt_f = _rolling_block(_daily(mkt, "mkt", []), "mkt", calendar, "news_mkt", []).drop(columns="mkt")

    # SECTOR: sector-wide articles -> every price-panel sector they name
    sec = arts[arts["scope"] == "SECTOR_WIDE"].copy()
    sec["sector"] = sec["sectors_pipe"].str.split("|")
    sec = sec.explode("sector")
    sec["sector"] = sec["sector"].map(lambda s: SECTOR_MAP.get(s, [s]))
    sec = sec.explode("sector")
    sec = sec[sec["sector"].isin(set(panel["sector_canonical"].dropna()))]
    sec_f = _rolling_block(_daily(sec, "sector", []), "sector", calendar, "news_sec", [])

    # COMPANY: PRIMARY/SECONDARY links, target sentiment, joined on the stock trading that day
    lk = links[links["relevance"].isin(["PRIMARY", "SECONDARY"])].copy()
    art_sent = arts.set_index("article_id")["sent"]
    lk["sent"], comp_source = target_sentiment(lk, arts, art_sent)
    lk = lk.merge(arts[["article_id", "session"] + extra], on="article_id", how="inner")
    lk["effective_ticker"] = lk["ticker"].replace(NEWS_TO_PANEL)
    comp_f = _rolling_block(_daily(lk, "effective_ticker", extra), "effective_ticker", calendar, "news_comp", extra)

    out = panel.merge(mkt_f, on="trading_date", how="left")
    out = out.merge(sec_f.rename(columns={"sector": "sector_canonical"}), on=["sector_canonical", "trading_date"], how="left")
    out = out.merge(comp_f, on=["effective_ticker", "trading_date"], how="left")
    # no news is "0 articles / has_news 0", never NaN; sentiment stays NaN when there is no news
    for c in out.columns:
        if any(t in c for t in ("_count_", "_has_news_", "_novelty_")) or c.startswith("news_comp_evt_"):
            out[c] = out[c].fillna(0.0)
        if c.endswith("_days_since_news"):
            out[c] = out[c].fillna(250.0)
    first_news = arts["session"].min()
    out = out[out["trading_date"] >= first_news].reset_index(drop=True)

    prov = {
        "articles_used": int(len(arts)), "first_news_session": str(first_news.date()),
        "scope_counts_used": arts["scope"].value_counts().to_dict(),
        "market_articles": int(len(mkt)), "sector_article_assignments": int(len(sec)),
        "company_links_used": int(len(lk)), "company_tickers_in_price_panel": int(lk["effective_ticker"].isin(panel["effective_ticker"]).groupby(lk["effective_ticker"]).any().sum()),
        "article_sentiment_source": sent_source, "company_sentiment_source": comp_source,
        "article_sentiment_coverage": round(float(arts["sent"].notna().mean()), 4),
        "timing_rule": f"usable on day t if published before {ACTIONABLE_CUTOFF} PKT on t (DATETIME precision); "
                       "date-only and after-cutoff articles from the next trading day",
        "precision_counts": arts["published_at_precision"].value_counts().to_dict(),
        "rows": int(len(out)), "share_rows_with_company_news_20d": round(float(out["news_comp_has_news_20d"].mean()), 4),
        "share_rows_with_sector_news_20d": round(float(out["news_sec_has_news_20d"].mean()), 4),
        "share_rows_with_market_news_5d": round(float(out["news_mkt_has_news_5d"].mean()), 4),
    }
    return out, prov


if __name__ == "__main__":
    panel, prov = build()
    panel.to_parquet(DATA / "track_c_news_panel_v2.parquet", index=False)
    (DATA / "track_c_news_panel_v2_provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov, indent=2))
    print("features:", len([c for c in panel.columns if c.startswith("news_")]))
