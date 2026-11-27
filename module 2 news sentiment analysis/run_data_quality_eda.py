"""Exploratory data analysis + data-quality checks for the Module 2 news corpus.

Run from inside the Module 2 folder (after run_pipeline.py):

    python run_data_quality_eda.py

Writes artifacts/reports/data_quality/DATA_QUALITY_REPORT.md and PNG charts next to it.
Re-run it after every data change (re-fetching headlines, daily ingestion, relabelling) so the
report in your thesis always matches the data the models were trained on.

Every check prints a PASS / WARN / FAIL status with the number behind it, so the report can be
read without opening the charts.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

ART = MODULE_ROOT / "artifacts"
OUT = ART / "reports" / "data_quality"
LABELS = ART / "labels"
CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]


def _status(ok: bool, warn: bool = False) -> str:
    return "PASS" if ok else ("WARN" if warn else "FAIL")


def _looks_like_url_slug(headline: str) -> bool:
    """Headlines rebuilt from URLs are sentence-case with no punctuation at all."""
    h = headline or ""
    return len(h) > 0 and h[1:] == h[1:].lower() and not re.search(r"[,%.'’:$?!()&\";-]", h)


def _save(fig, name: str) -> str:
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return name


def main() -> Path:
    import matplotlib

    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ART / "processed_data" / "processed_articles.parquet")
    df["date"] = pd.to_datetime(df["publication_date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["hl_words"] = df["clean_headline"].fillna("").str.split().str.len()
    df["is_slug"] = df["clean_headline"].fillna("").map(_looks_like_url_slug)
    df["has_ticker"] = df["tickers_pipe"].fillna("").ne("")
    n = len(df)
    checks: List[Tuple[str, str, str]] = []
    charts: List[Tuple[str, str]] = []

    # ---------------- 1. Volume over time and by source
    fig, ax = plt.subplots(figsize=(9, 3.5))
    df["year"].value_counts().sort_index().plot.bar(ax=ax, color="#4c72b0")
    ax.set_title("Articles per year"); ax.set_xlabel(""); ax.set_ylabel("articles")
    charts.append(("Articles per year", _save(fig, "articles_per_year.png")))
    recent_share = float((df["year"] >= df["year"].max() - 1).mean())
    checks.append(("Time balance (share of articles in the last 2 years)", f"{recent_share:.1%}",
                   _status(recent_share < 0.4, warn=recent_share < 0.7)))
    thin_years = df["year"].value_counts()
    thin = sorted(int(y) for y, c in thin_years.items() if c < 100)
    checks.append(("Years with < 100 articles", ", ".join(map(str, thin)) or "none", _status(not thin, warn=True)))

    fig, ax = plt.subplots(figsize=(7, 3.5))
    df["source"].value_counts().plot.barh(ax=ax, color="#55a868")
    ax.set_title("Articles by source"); ax.invert_yaxis()
    charts.append(("Articles by source", _save(fig, "articles_by_source.png")))
    src_norm = df["source"].str.lower().str.replace(r"\s+business$", "", regex=True)
    dup_names = int(df["source"].nunique() - src_norm.nunique())
    checks.append(("Source names that differ only by case/suffix (e.g. DAWN vs Dawn)", str(dup_names),
                   _status(dup_names == 0, warn=True)))

    # ---------------- 2. Text quality
    cov = df["text_coverage"].value_counts(normalize=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    cov.plot.bar(ax=ax, color="#c44e52"); ax.set_title("Text coverage"); ax.set_ylabel("share")
    charts.append(("Text coverage", _save(fig, "text_coverage.png")))
    full = float(cov.get("FULL_TEXT", 0.0))
    checks.append(("Articles with full body text", f"{full:.1%}", _status(full > 0.5, warn=full > 0.1)))
    slug = float(df["is_slug"].mean())
    checks.append(("Headlines that look rebuilt from URL slugs", f"{slug:.1%}", _status(slug < 0.05, warn=slug < 0.3)))
    mojibake = int(df["clean_headline"].fillna("").str.contains(r"%[0-9a-fA-F]{2}|â€", regex=True).sum())
    checks.append(("Headlines with encoding debris (%e2, â€)", str(mojibake), _status(mojibake == 0, warn=mojibake < 200)))
    dup_hl = int(df["clean_headline"].str.lower().duplicated().sum())
    checks.append(("Duplicate headlines after de-duplication", str(dup_hl), _status(dup_hl == 0, warn=True)))

    fig, ax = plt.subplots(figsize=(6, 3))
    df["hl_words"].clip(upper=30).plot.hist(bins=30, ax=ax, color="#8172b2")
    ax.set_title("Headline length (words)")
    charts.append(("Headline length", _save(fig, "headline_length.png")))
    short = float((df["hl_words"] <= 4).mean())
    checks.append(("Headlines with <= 4 words (often truncated slugs)", f"{short:.1%}", _status(short < 0.05, warn=True)))

    # ---------------- 3. Timestamps
    ts = pd.to_datetime(df["publication_timestamp"], errors="coerce", utc=True).dt.tz_convert("Asia/Karachi")
    midnight = float(((ts.dt.hour == 0) & (ts.dt.minute == 0)).mean())
    checks.append(("Timestamps with no time of day (date only)", f"{midnight:.1%}",
                   _status(midnight < 0.2, warn=True)))
    missing_ts = int(ts.isna().sum())
    checks.append(("Missing publication timestamps", str(missing_ts), _status(missing_ts == 0)))
    future = int((ts > pd.Timestamp.now(tz="Asia/Karachi") + pd.Timedelta(minutes=5)).sum())
    checks.append(("Timestamps in the future (would break point-in-time rules)", str(future), _status(future == 0)))

    # ---------------- 4. Domain relevance and entity linking
    off = float((df["scope"] == "OTHER").mean())
    checks.append(("Articles not about the PSX / economy (scope OTHER)", f"{off:.1%}", _status(off < 0.3, warn=off < 0.6)))
    checks.append(("Articles linked to at least one PSX ticker", f"{df['has_ticker'].mean():.1%}", "INFO"))
    tick = df["tickers_pipe"].fillna("").str.split("|").explode()
    tick = tick[tick != ""].value_counts().head(20)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    tick.plot.barh(ax=ax, color="#937860"); ax.invert_yaxis(); ax.set_title("Top 20 linked tickers")
    charts.append(("Top linked tickers", _save(fig, "top_tickers.png")))

    # ---------------- 5. Sentiment distribution over time
    raw_col = "finbert_raw_sentiment" if "finbert_raw_sentiment" in df.columns else "sentiment"
    share = pd.crosstab(df["year"], df["sentiment"], normalize="index").reindex(columns=CLASSES).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    share.plot.area(ax=ax, color=["#55a868", "#c44e52", "#cccccc"]); ax.set_ylim(0, 1)
    ax.set_title("Sentiment share per year (current model)"); ax.set_xlabel("")
    charts.append(("Sentiment over time", _save(fig, "sentiment_over_time.png")))
    if raw_col != "sentiment":
        changed = float((df[raw_col] != df["sentiment"]).mean())
        checks.append(("Labels changed by the stacked calibrator", f"{changed:.1%}", "INFO"))

    # ---------------- 6. Label sets
    label_rows = []
    holdout = set()
    hp = LABELS / "eval_v101_holdout_article_ids.json"
    if hp.exists():
        holdout = set(json.loads(hp.read_text(encoding="utf-8"))["article_ids"])
    for name, col in [("eval_v101_adjudication_master.csv", "adjudicated_article_sentiment"),
                      ("psx_fresh_test_300_labeling_sheet.csv", "human_verified_label"),
                      ("psx_300_training_labeling_sheet.csv", "human_verified_label")]:
        p = LABELS / name
        if not p.exists():
            continue
        lab = pd.read_csv(p, dtype=str)
        filled = lab[col].fillna("").str.upper().isin(CLASSES) if col in lab else pd.Series(False, index=lab.index)
        dist = lab.loc[filled, col].str.upper().value_counts().to_dict() if filled.any() else {}
        overlap = int(lab["article_id"].isin(holdout).sum()) if "eval" not in name and "article_id" in lab else 0
        copy = None
        if "ai_reference_label" in lab and filled.any():
            copy = float((lab.loc[filled, "ai_reference_label"].str.upper() == lab.loc[filled, col].str.upper()).mean())
        two_ann = ("annotator_2_sentiment" in lab and lab["annotator_2_sentiment"].fillna("").str.strip().ne("").any())
        label_rows.append((name, int(filled.sum()), dist, overlap, copy, two_ann if "eval" in name else None))
        if overlap:
            checks.append((f"{name}: rows that are also in the 250 holdout", str(overlap), "FAIL"))
        if copy is not None and copy >= 0.98:
            checks.append((f"{name}: labels identical to model labels", f"{copy:.0%}", "FAIL"))
        if "eval" in name:
            checks.append((f"{name}: second annotator present", "yes" if two_ann else "no", _status(two_ann, warn=True)))

    # ---------------- report
    lines = [
        "# Module 2 news corpus: EDA and data-quality report",
        "",
        f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from "
        f"`processed_articles.parquet` ({n:,} articles, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}).",
        "",
        "## Checks",
        "",
        "| Check | Value | Status |",
        "|---|---|---|",
    ] + [f"| {c} | {v} | {s} |" for c, v, s in checks] + [
        "",
        "## Label sets",
        "",
        "| File | Labelled rows | Class counts | Overlap with holdout | Agreement with model label | Two annotators |",
        "|---|---|---|---|---|---|",
    ] + [
        f"| {f} | {k} | {d} | {o} | {'' if c is None else f'{c:.0%}'} | {'' if t is None else ('yes' if t else 'no')} |"
        for f, k, d, o, c, t in label_rows
    ] + ["", "## Charts", ""] + [f"### {t}\n\n![{t}]({f})\n" for t, f in charts]
    report = OUT / "DATA_QUALITY_REPORT.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(f"[{s:4}] {c}: {v}" for c, v, s in checks))
    print(f"\nReport: {report}")
    return report


if __name__ == "__main__":
    main()
