"""Comprehensive EDA, unified CSV export, and full-corpus Sentiment Analysis report for Module 2."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


MODULE_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = MODULE_ROOT / "artifacts"
PROCESSED_PARQUET = ARTIFACTS_DIR / "processed_data" / "processed_articles.parquet"
UNIFIED_CSV = ARTIFACTS_DIR / "processed_data" / "unified_news_corpus.csv"
COMPANY_LATEST_CSV = ARTIFACTS_DIR / "processed_data" / "company_sentiment_latest_v101.csv"
EVAL_ANNOTATOR_1 = ARTIFACTS_DIR / "labels" / "eval_v101_annotator_1.csv"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "eda_charts"
REPORT_MD = REPORTS_DIR / "EDA_AND_SENTIMENT_REPORT.md"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROCESSED_PARQUET)
    df["pub_dt"] = pd.to_datetime(df["publication_timestamp"], errors="coerce", utc=True)
    df["year"] = df["pub_dt"].dt.year
    df["headline_len_chars"] = df["clean_headline"].fillna("").str.len()
    df["headline_len_words"] = df["clean_headline"].fillna("").str.split().str.len()

    # 1. Export unified single-file CSV
    export_cols = [
        "article_id",
        "publication_timestamp",
        "publication_date",
        "source",
        "language",
        "text_coverage",
        "clean_headline",
        "scope",
        "tickers_pipe",
        "sectors_pipe",
        "sentiment",
        "prob_positive",
        "prob_negative",
        "prob_neutral",
        "sentiment_confidence",
        "event_types_pipe",
        "original_url",
    ]
    df[export_cols].to_csv(UNIFIED_CSV, index=False, encoding="utf-8")

    # 2. EDA & Sentiment aggregations
    total_articles = len(df)
    date_min = str(df["pub_dt"].min())
    date_max = str(df["pub_dt"].max())
    source_counts = df["source"].value_counts()
    coverage_counts = df["text_coverage"].value_counts()
    scope_counts = df["scope"].value_counts()
    sentiment_counts = df["sentiment"].value_counts()

    # Ticker counts
    ticker_counter: Counter[str] = Counter()
    for val in df["tickers_pipe"].dropna():
        for t in str(val).split("|"):
            t = t.strip()
            if t:
                ticker_counter[t] += 1

    # Event counts
    event_counter: Counter[str] = Counter()
    for val in df["event_types_pipe"].dropna():
        for e in str(val).split("|"):
            e = e.strip()
            if e:
                event_counter[e] += 1

    # Yearly sentiment
    yearly_sent = pd.crosstab(df["year"], df["sentiment"]).sort_index()
    for col in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        if col not in yearly_sent.columns:
            yearly_sent[col] = 0
    yearly_sent = yearly_sent[["POSITIVE", "NEGATIVE", "NEUTRAL"]]
    yearly_sent["TOTAL"] = yearly_sent.sum(axis=1)
    yearly_sent["NET_SENTIMENT"] = (
        (yearly_sent["POSITIVE"] - yearly_sent["NEGATIVE"]) / yearly_sent["TOTAL"].clip(lower=1)
    ).round(4)

    # Source sentiment
    source_sent = pd.crosstab(df["source"], df["sentiment"])
    for col in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        if col not in source_sent.columns:
            source_sent[col] = 0
    source_sent = source_sent[["POSITIVE", "NEGATIVE", "NEUTRAL"]]
    source_sent["TOTAL"] = source_sent.sum(axis=1)
    source_sent = source_sent.sort_values("TOTAL", ascending=False)

    # Coverage sentiment
    cov_sent = pd.crosstab(df["text_coverage"], df["sentiment"])
    for col in ("POSITIVE", "NEGATIVE", "NEUTRAL"):
        if col not in cov_sent.columns:
            cov_sent[col] = 0
    cov_sent = cov_sent[["POSITIVE", "NEGATIVE", "NEUTRAL"]]
    cov_sent["TOTAL"] = cov_sent.sum(axis=1)
    cov_sent["MEAN_CONF"] = df.groupby("text_coverage")["sentiment_confidence"].mean().round(4)

    # Company latest sentiment
    company_df = pd.read_csv(COMPANY_LATEST_CSV)
    top_vol_companies = company_df.sort_values("total_unique_articles", ascending=False).head(15)
    most_pos_companies = company_df[company_df["total_unique_articles"] >= 5].sort_values(
        "rolling_30d_sentiment", ascending=False
    ).head(10)
    most_neg_companies = company_df[company_df["total_unique_articles"] >= 5].sort_values(
        "rolling_30d_sentiment", ascending=True
    ).head(10)

    # 3. Generate Charts
    plt.style.use("seaborn-v0_8-whitegrid")

    # Chart 1: Articles & Sentiment by Year
    fig, ax = plt.subplots(figsize=(12, 5))
    yearly_sent[["POSITIVE", "NEUTRAL", "NEGATIVE"]].plot(
        kind="bar", stacked=True, ax=ax, color=["#2ca02c", "#7f7f7f", "#d62728"], width=0.8
    )
    ax.set_title("PSX News Corpus Volume & FinBERT Sentiment by Year (2002-2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Article Count")
    ax.legend(title="Sentiment")
    plt.xticks(rotation=45)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "articles_by_year.png", dpi=150)
    plt.close(fig)

    # Chart 2: Top Sources
    fig, ax = plt.subplots(figsize=(10, 5))
    source_sent[["POSITIVE", "NEUTRAL", "NEGATIVE"]].plot(
        kind="barh", stacked=True, ax=ax, color=["#2ca02c", "#7f7f7f", "#d62728"]
    )
    ax.invert_yaxis()
    ax.set_title("News Volume & Sentiment Breakdown by Source", fontsize=13, fontweight="bold")
    ax.set_xlabel("Article Count")
    ax.set_ylabel("Source")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "articles_by_source.png", dpi=150)
    plt.close(fig)

    # Chart 3: Sentiment Overview & Confidence
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"NEUTRAL": "#7f7f7f", "NEGATIVE": "#d62728", "POSITIVE": "#2ca02c"}
    s_order = ["POSITIVE", "NEUTRAL", "NEGATIVE"]
    s_vals = [int(sentiment_counts.get(k, 0)) for k in s_order]
    axes[0].bar(s_order, s_vals, color=[colors[k] for k in s_order])
    axes[0].set_title("Overall FinBERT Sentiment Distribution (N=40,496)", fontweight="bold")
    axes[0].set_ylabel("Articles")
    for idx, v in enumerate(s_vals):
        axes[0].text(idx, v + 300, f"{v:,}\n({v/total_articles*100:.1f}%)", ha="center", fontsize=9)

    axes[1].hist(df["sentiment_confidence"].dropna(), bins=25, color="#1f77b4", edgecolor="white")
    axes[1].axvline(df["sentiment_confidence"].mean(), color="red", linestyle="--", label=f"Mean = {df['sentiment_confidence'].mean():.3f}")
    axes[1].set_title("FinBERT Prediction Confidence Distribution", fontweight="bold")
    axes[1].set_xlabel("Confidence")
    axes[1].set_ylabel("Articles")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "sentiment_overview.png", dpi=150)
    plt.close(fig)

    # Chart 4: Top 15 PSX Tickers
    top15 = top_vol_companies.sort_values("total_unique_articles", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ["#2ca02c" if x > 0 else ("#d62728" if x < 0 else "#7f7f7f") for x in top15["rolling_30d_sentiment"]]
    ax.barh(top15["canonical_ticker"], top15["total_unique_articles"], color=bar_colors)
    ax.set_title("Top 15 Most Mentioned PSX Tickers (Colored by 30d Net Sentiment)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Unique Articles")
    ax.set_ylabel("PSX Ticker")
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "top_psx_tickers_sentiment.png", dpi=150)
    plt.close(fig)

    # Check 250-article annotation template status
    eval_df = pd.read_csv(EVAL_ANNOTATOR_1)
    labeled_count = int(eval_df["human_article_sentiment"].dropna().astype(str).str.strip().ne("").sum())

    # 4. Write Markdown Report
    md_lines = [
        "# PSX News Data — Unified EDA & Sentiment Analysis Report",
        "",
        "## 1. Unified Dataset Summary",
        f"- **Canonical Deduplicated Corpus**: `{total_articles:,}` articles (from `40,721` raw rows across 4 primary sources)",
        f"- **Unified CSV Export**: `{UNIFIED_CSV.name}` (`{total_articles:,}` rows)",
        f"- **Date Range (UTC)**: `{date_min}` to `{date_max}`",
        f"- **Languages**: `{dict(df['language'].value_counts())}`",
        f"- **Distinct PSX Tickers Linked**: `{len(ticker_counter)}`",
        "",
        "## 2. Exploratory Data Analysis (EDA)",
        "### 2.1 Headline Length Statistics",
        f"- **Character length**: mean=`{df['headline_len_chars'].mean():.1f}`, median=`{df['headline_len_chars'].median():.1f}`, min=`{df['headline_len_chars'].min()}`, max=`{df['headline_len_chars'].max()}`",
        f"- **Word count**: mean=`{df['headline_len_words'].mean():.1f}`, median=`{df['headline_len_words'].median():.1f}`, min=`{df['headline_len_words'].min()}`, max=`{df['headline_len_words'].max()}`",
        "",
        "### 2.2 Text Coverage & Scope",
        "| Text Coverage | Articles | Share | Mean Confidence |",
        "|---|---:|---:|---:|",
    ]
    for cov, row in cov_sent.iterrows():
        md_lines.append(f"| `{cov}` | {int(row['TOTAL']):,} | {row['TOTAL']/total_articles*100:.2f}% | {row['MEAN_CONF']:.4f} |")

    md_lines.extend([
        "",
        "| Article Scope | Articles | Share |",
        "|---|---:|---:|",
    ])
    for sc, cnt in scope_counts.items():
        md_lines.append(f"| `{sc}` | {int(cnt):,} | {cnt/total_articles*100:.2f}% |")

    md_lines.extend([
        "",
        "### 2.3 Source Distribution & Sentiment",
        "| Source | Total | Positive | Neutral | Negative |",
        "|---|---:|---:|---:|---:|",
    ])
    for src, row in source_sent.iterrows():
        md_lines.append(
            f"| {src} | {int(row['TOTAL']):,} | {int(row['POSITIVE']):,} | {int(row['NEUTRAL']):,} | {int(row['NEGATIVE']):,} |"
        )

    md_lines.extend([
        "",
        "## 3. Full-Corpus FinBERT Sentiment Analysis",
        f"- **Model**: `ProsusAI/finbert` (`finbert_prosusai_v1`)",
        f"- **Mean Confidence**: `{df['sentiment_confidence'].mean():.4f}` (median: `{df['sentiment_confidence'].median():.4f}`)",
        f"- **Overall Sentiment**: `NEUTRAL`={int(sentiment_counts.get('NEUTRAL', 0)):,} ({sentiment_counts.get('NEUTRAL', 0)/total_articles*100:.1f}%), "
        f"`NEGATIVE`={int(sentiment_counts.get('NEGATIVE', 0)):,} ({sentiment_counts.get('NEGATIVE', 0)/total_articles*100:.1f}%), "
        f"`POSITIVE`={int(sentiment_counts.get('POSITIVE', 0)):,} ({sentiment_counts.get('POSITIVE', 0)/total_articles*100:.1f}%)",
        "",
        "### 3.1 Top 15 PSX Tickers by Coverage",
        "| Ticker | Total Articles | 30d Rolling Sentiment | 30d Pos | 30d Neg | 30d Neu |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for _, r in top_vol_companies.iterrows():
        md_lines.append(
            f"| `{r['canonical_ticker']}` | {int(r['total_unique_articles'])} | {r['rolling_30d_sentiment']:.4f} | "
            f"{int(r['pos_count_30d'])} | {int(r['neg_count_30d'])} | {int(r['neu_count_30d'])} |"
        )

    md_lines.extend([
        "",
        "### 3.2 Top Event Categories",
        "| Event Category | Count |",
        "|---|---:|",
    ])
    for ev, cnt in event_counter.most_common(15):
        md_lines.append(f"| `{ev}` | {cnt:,} |")

    md_lines.extend([
        "",
        "## 4. 250-Article Manual Labeling & Evaluation Status",
        f"- **250-Article Blind Annotation Sheet**: `eval_v101_annotator_1.csv` (`{len(eval_df)}` rows)",
        f"- **Currently Labeled**: `{labeled_count}` / `250`",
        "- **Interactive CLI Labeling Helper**: Run `label_cli.py` to label articles one-by-one with instant auto-save after every entry.",
        "- **Evaluation Status**: `WAITING_FOR_HUMAN_ANNOTATIONS` (model predictions are NOT treated as human ground truth).",
        "",
        "## 5. Generated Charts",
        "- `eda_charts/articles_by_year.png`",
        "- `eda_charts/articles_by_source.png`",
        "- `eda_charts/sentiment_overview.png`",
        "- `eda_charts/top_psx_tickers_sentiment.png`",
    ])

    REPORT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Exported unified CSV: {UNIFIED_CSV}")
    print(f"Exported report: {REPORT_MD}")
    print(f"Exported 4 charts to: {CHARTS_DIR}")
    print(f"250-article sheet labeled count: {labeled_count}/250")


if __name__ == "__main__":
    main()
