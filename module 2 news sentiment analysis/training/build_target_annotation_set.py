"""Build the human annotation set for TARGET-SPECIFIC financial sentiment (1,500-3,000 items).

WHY
---
The previous fine-tuning data were labelled with FinBERT's help, so a model trained on them partly
learns to copy FinBERT. The fix is an independent, human-annotated set where each item asks:
"Is this news good, bad or neutral FOR THIS TARGET?" (a company, a sector, or the market).

Each row is one (article, target) pair. Two annotators label every row without seeing any model
output; disagreements are adjudicated (training/adjudicate_labels.py). See
artifacts/labels/TARGET_SENTIMENT_GUIDELINES.md.

SAMPLING (fixed seed)
    60% company targets (COMPANY_SPECIFIC links), 15% sector targets, 25% market targets,
    stratified by year so old and new news are both represented, at most 25 items per ticker so
    a few heavily covered companies (OGDC, PIA, KEL) do not dominate.
    `event_id` groups copies of the same story (same canonical story / same day + same target)
    so that training/validation/test splits never separate one event across sets (no leakage).

USAGE (from the module folder, after entity_linking.regenerate_mappings)
    python -m training.build_target_annotation_set --n 2000
Output: artifacts/labels/target_sentiment_annotation_set.csv
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE))
from sentiment.target_input import MARKET_TARGET, target_focused_text, target_label  # noqa: E402

PROC = MODULE / "artifacts" / "processed_data"
LABELS = MODULE / "artifacts" / "labels"
SEED = 42
SHARES = {"company": 0.60, "sector": 0.15, "market": 0.25}
MAX_PER_TICKER = 25
LABEL_SET = "POSITIVE | NEGATIVE | NEUTRAL | NOT_ABOUT_TARGET"


def _event_id(date: str, target: str, headline: str) -> str:
    """Same day + same target + same first 6 content words = same event."""
    words = [w for w in re.sub(r"[^a-z0-9 ]", " ", (headline or "").lower()).split() if len(w) > 2][:6]
    key = f"{str(date)[:10]}|{target}|{' '.join(words)}"
    return "EV" + hashlib.sha1(key.encode()).hexdigest()[:12]


def _stratified(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Equal share per year (as far as data allow), random within year."""
    if df.empty or n <= 0:
        return df.head(0)
    df = df.assign(_year=pd.to_datetime(df["published_at"].str[:10], errors="coerce").dt.year.fillna(0).astype(int))
    years = sorted(df["_year"].unique())
    per_year = max(1, n // len(years))
    parts = [g.sample(min(len(g), per_year), random_state=int(rng.integers(1e9))) for _, g in df.groupby("_year")]
    out = pd.concat(parts)
    if len(out) < n:                                   # top up from what is left
        rest = df.drop(out.index)
        out = pd.concat([out, rest.sample(min(len(rest), n - len(out)), random_state=SEED)])
    return out.head(n).drop(columns="_year")


def build(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    arts = pd.read_parquet(PROC / "articles_v2.parquet")
    links = pd.read_parquet(PROC / "article_company_links_v2.parquet")
    links = links[links["relevance"].isin(["PRIMARY", "SECONDARY"])]
    a = arts.set_index("article_id")

    # company items, capped per ticker
    comp = links.merge(arts[["article_id", "description", "body", "scope"]], on="article_id", how="left")
    # Shuffle, then keep the first MAX_PER_TICKER rows of each ticker. (groupby().apply() would drop
    # the "ticker" column under pandas 3.)
    comp = comp.sample(frac=1.0, random_state=SEED).groupby("ticker", sort=False).head(MAX_PER_TICKER)
    comp = _stratified(comp, int(n * SHARES["company"]), rng)
    from entity_linking.ticker_mapper import PSXTickerMapper
    mapper = PSXTickerMapper()

    def name_of(t: str) -> str:
        e = mapper.get_entry(t)
        return e.company_name if e and e.company_name else ""

    rows = []
    for r in comp.itertuples():
        text, k = target_focused_text(r.headline, f"{r.description or ''} {r.body or ''}".strip(),
                                      [r.matched_text, r.ticker])
        rows.append({"target_type": "COMPANY", "target_ticker": r.ticker, "target_sector": "",
                     "target": target_label(r.ticker, name_of(r.ticker), ""), "article_id": r.article_id,
                     "published_at": r.published_at, "source": r.source, "url": r.url,
                     "headline": r.headline, "text_for_annotation": text, "link_evidence": r.evidence_span})

    for scope, ttype, share in (("SECTOR_WIDE", "SECTOR", SHARES["sector"]), ("MARKET_WIDE", "MARKET", SHARES["market"])):
        pool = arts[arts["scope"] == scope]
        pick = _stratified(pool, int(n * share), rng)
        for r in pick.itertuples():
            sector = (r.sectors_pipe or "").split("|")[0] if ttype == "SECTOR" else ""
            text, _ = target_focused_text(r.headline, f"{r.description or ''} {r.body or ''}".strip(), [])
            rows.append({"target_type": ttype, "target_ticker": "", "target_sector": sector,
                         "target": target_label("", "", sector) if ttype == "SECTOR" else MARKET_TARGET,
                         "article_id": r.article_id, "published_at": r.published_at, "source": r.source,
                         "url": r.url, "headline": r.headline, "text_for_annotation": text, "link_evidence": ""})

    out = pd.DataFrame(rows)
    out["event_id"] = [_event_id(d, t, h) for d, t, h in zip(out["published_at"], out["target"], out["headline"])]
    out = out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)   # annotators see a random order
    out.insert(0, "item_id", [f"T{i + 1:04d}" for i in range(len(out))])
    for col in ("annotator_1_label", "annotator_2_label", "adjudicated_label", "is_human_verified",
                "annotator_notes"):
        out[col] = ""
    out["allowed_labels"] = LABEL_SET
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the target-specific sentiment annotation set")
    ap.add_argument("--n", type=int, default=2000, help="items to sample (1500-3000 recommended)")
    a = ap.parse_args()
    df = build(a.n)
    LABELS.mkdir(parents=True, exist_ok=True)
    out = LABELS / "target_sentiment_annotation_set.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} items to {out}")
    print(df["target_type"].value_counts().to_string())
    print("distinct events:", df["event_id"].nunique(), "| distinct tickers:", df["target_ticker"].replace("", np.nan).nunique())
