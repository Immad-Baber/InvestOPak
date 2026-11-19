"""
Master News Data Pipeline & Sentiment Analysis Orchestrator
Executes collection across 5 sources (Business Recorder, DAWN, Tribune, Mettis, Profit),
performs entity & sector tagging for all PSX sectors, applies financial sentiment scoring,
and generates master datasets and sector sentiment indexes from 2002 to 2026.
"""

import os
import sys
import glob
import json
import shutil
import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict

pipeline_dir = os.path.dirname(os.path.abspath(__file__))
if pipeline_dir not in sys.path:
    sys.path.append(pipeline_dir)

from sector_taxonomy import SectorEntityMatcher, SECTOR_TAXONOMY
from sentiment_analyzer import FinancialSentimentAnalyzer
from brecorder_collector import BRecorderCollector
from dawn_collector import DAWNCollector
from tribune_collector import TribuneCollector
from mettis_collector import MettisCollector
from profit_collector import ProfitCollector

BASE_DIR = r"PSX-prototype-\InvestOPak\news data"
ROOT_MIRROR = "news data"

# Landmark historical dates spanning every market era from 2002 to 2026
HISTORICAL_LANDMARK_DATES = [
    # 2002-2007: Early digital era & privatization rally
    "2002-06-15", "2002-12-10", "2003-05-20", "2003-11-15",
    "2004-04-10", "2004-09-25", "2005-02-15", "2005-03-16",
    "2005-08-20", "2006-03-10", "2006-06-25", "2007-04-15", "2007-10-18",
    # 2008-2013: Global Financial Crisis, KSE Floor, IMF
    "2008-08-28", "2008-12-15", "2009-03-20", "2009-08-14",
    "2010-06-10", "2011-01-15", "2011-09-20", "2012-04-20", "2012-11-10", "2013-05-15",
    # 2014-2017: CPEC, MSCI Emerging Market Upgrade, 53k Bull Run
    "2014-04-25", "2014-10-15", "2015-04-20", "2015-09-10",
    "2016-06-15", "2016-12-20", "2017-05-25",
    # 2018-2022: Policy Rate Hikes, COVID Crash & Post-COVID Surge
    "2018-07-26", "2019-01-15", "2019-07-05", "2020-03-24",
    "2020-06-25", "2020-12-15", "2021-06-12", "2021-11-20", "2022-04-10", "2022-08-30",
    # 2023-2026: IMF SBA, Historic 100k+ PSX Rally, Rate Cuts
    "2023-06-30", "2023-11-15", "2024-03-20", "2024-06-15",
    "2024-09-12", "2025-01-15", "2025-06-20", "2026-01-10", "2026-05-18", "2026-11-17"
]

def run_collection():
    """Runs all 5 collectors and stores raw data in news data/raw/."""
    print("=" * 60, flush=True)
    print("STEP 1: COLLECTING MULTI-YEAR NEWS FROM 5 CORE SOURCES", flush=True)
    print("=" * 60, flush=True)
    
    # 1. Business Recorder
    print("\n[1/5] Collecting Business Recorder...", flush=True)
    br_col = BRecorderCollector(os.path.join(BASE_DIR, "raw", "brecorder"))
    br_col.run(max_enrich=25)
    
    # 2. DAWN
    print("\n[2/5] Collecting DAWN (historical archives 2002-2026)...", flush=True)
    dawn_col = DAWNCollector(os.path.join(BASE_DIR, "raw", "dawn"))
    dawn_col.run(historical_sample_dates=HISTORICAL_LANDMARK_DATES, max_enrich=30)
    
    # 3. The Express Tribune
    print("\n[3/5] Collecting The Express Tribune (sitemaps 2011-2026)...", flush=True)
    trib_col = TribuneCollector(os.path.join(BASE_DIR, "raw", "tribune"))
    sitemap_indices = [1, 5, 10, 15, 20, 25, 30, 33]
    trib_col.run(sitemap_indices=sitemap_indices, max_enrich=20)
    
    # 4. Mettis Global
    print("\n[4/5] Collecting Mettis Global (PSX equities, corporate announcements, forex)...", flush=True)
    mettis_col = MettisCollector(os.path.join(BASE_DIR, "raw", "mettis"))
    mettis_col.run()
    
    # 5. Profit by Pakistan Today
    print("\n[5/5] Collecting Profit by Pakistan Today (investigative reports 2016-2026)...", flush=True)
    prof_col = ProfitCollector(os.path.join(BASE_DIR, "raw", "profit"))
    prof_col.run()

def process_and_analyze() -> pd.DataFrame:
    """
    Ingests all raw jsonl files, applies SectorEntityMatcher and FinancialSentimentAnalyzer,
    deduplicates, and produces master datasets.
    """
    print("\n" + "=" * 60, flush=True)
    print("STEP 2: NORMALIZING, TAGGING SECTORS & COMPUTING SENTIMENT", flush=True)
    print("=" * 60, flush=True)
    
    matcher = SectorEntityMatcher()
    analyzer = FinancialSentimentAnalyzer()
    
    raw_files = glob.glob(os.path.join(BASE_DIR, "raw", "*", "*.jsonl"))
    print(f"Found {len(raw_files)} raw batch files to process.", flush=True)
    
    all_records = []
    seen_urls = set()
    seen_titles = set()
    
    for fpath in raw_files:
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    url = item.get('url', '').strip()
                    headline = item.get('headline', '').strip()
                    
                    if not headline or len(headline) < 10:
                        continue
                        
                    url_clean = url.lower().rstrip('/')
                    title_clean = "".join(c for c in headline.lower() if c.isalnum())
                    
                    if url_clean in seen_urls or title_clean in seen_titles:
                        continue
                    seen_urls.add(url_clean)
                    seen_titles.add(title_clean)
                    
                    summary = item.get('summary', '').strip()
                    content = item.get('content', '').strip()
                    body_text = content if content else summary
                    
                    # Sector & Entity Extraction
                    match_res = matcher.analyze_text(f"{headline}. {body_text}")
                    
                    # Financial Sentiment Analysis
                    sent_res = analyzer.analyze(body_text, headline)
                    
                    # Standardize published timestamp
                    pub_str = item.get('published_at', '')
                    clean_date = None
                    try:
                        if pub_str:
                            if len(pub_str) == 10 and pub_str[4] == '-' and pub_str[7] == '-':
                                clean_date = pub_str
                            else:
                                parsed = pd.to_datetime(pub_str, utc=True)
                                clean_date = parsed.strftime('%Y-%m-%d')
                    except Exception:
                        pass
                    if not clean_date:
                        clean_date = datetime.now().strftime('%Y-%m-%d')
                        
                    all_records.append({
                        "news_id": item.get('news_id', f"news_{len(all_records)}"),
                        "source": item.get('source', 'Unknown'),
                        "published_at": clean_date,
                        "headline": headline,
                        "summary": summary[:400] if summary else headline,
                        "content_length": len(content),
                        "url": url,
                        "primary_sector": match_res['primary_sector'],
                        "all_sectors": ", ".join(match_res['sectors']),
                        "sector_count": len(match_res['sectors']),
                        "tickers": ", ".join(match_res['tickers']),
                        "ticker_count": len(match_res['tickers']),
                        "companies": ", ".join(match_res['companies']),
                        "is_psx_relevant": match_res['is_psx_relevant'],
                        "relevance_score": match_res['relevance_score'],
                        "sentiment_score": sent_res['sentiment_score'],
                        "sentiment_label": sent_res['sentiment_label'],
                        "sentiment_confidence": sent_res['confidence'],
                        "bullish_indicators": ", ".join(sent_res['bullish_indicators']),
                        "bearish_indicators": ", ".join(sent_res['bearish_indicators'])
                    })
                except Exception:
                    continue
                    
    df = pd.DataFrame(all_records)
    print(f"Total processed and deduplicated articles: {len(df)}", flush=True)
    
    if df.empty:
        print("Warning: No records were processed!", flush=True)
        return df
        
    df['published_at'] = pd.to_datetime(df['published_at'])
    df = df.sort_values(by='published_at', ascending=False).reset_index(drop=True)
    
    # Save Master Corpus in parquet and csv
    proc_dir = os.path.join(BASE_DIR, "processed")
    os.makedirs(proc_dir, exist_ok=True)
    
    parquet_path = os.path.join(proc_dir, "master_news_corpus.parquet")
    csv_path = os.path.join(proc_dir, "master_news_corpus.csv")
    
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"Saved master corpus to:\n  - {parquet_path}\n  - {csv_path}", flush=True)
    
    return df

def generate_sector_sentiment_indices(df: pd.DataFrame):
    """
    Computes daily sector sentiment indices and audit metadata.
    """
    print("\n" + "=" * 60, flush=True)
    print("STEP 3: COMPUTING SECTOR SENTIMENT INDICES & SUMMARY", flush=True)
    print("=" * 60, flush=True)
    
    if df.empty:
        return None
        
    results_dir = os.path.join(BASE_DIR, "sentiment_results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Daily Sector Sentiment Aggregation
    daily_groups = []
    for sector in SECTOR_TAXONOMY.keys():
        sec_df = df[df['all_sectors'].str.contains(sector, na=False, regex=False)]
        if sec_df.empty:
            continue
            
        daily = sec_df.groupby('published_at').agg(
            article_count=('news_id', 'count'),
            avg_sentiment=('sentiment_score', 'mean'),
            median_sentiment=('sentiment_score', 'median'),
            avg_confidence=('sentiment_confidence', 'mean'),
            bullish_count=('sentiment_label', lambda s: (s == 'Bullish').sum()),
            bearish_count=('sentiment_label', lambda s: (s == 'Bearish').sum()),
            neutral_count=('sentiment_label', lambda s: (s == 'Neutral').sum())
        ).reset_index()
        daily['sector'] = sector
        daily_groups.append(daily)
        
    if daily_groups:
        daily_df = pd.concat(daily_groups, ignore_index=True)
        daily_df = daily_df.sort_values(by=['published_at', 'sector']).reset_index(drop=True)
        daily_df.to_parquet(os.path.join(results_dir, "sector_sentiment_daily.parquet"), index=False)
        daily_df.to_csv(os.path.join(results_dir, "sector_sentiment_daily.csv"), index=False)
        print(f"Saved daily sector sentiment ({len(daily_df)} records) to sentiment_results/.", flush=True)
        
    # Source & Sector Coverage Audit
    source_counts = df['source'].value_counts().to_dict()
    sector_counts = df['primary_sector'].value_counts().to_dict()
    label_counts = df['sentiment_label'].value_counts().to_dict()
    
    min_date = str(df['published_at'].min().date())
    max_date = str(df['published_at'].max().date())
    
    summary = {
        "total_articles": len(df),
        "date_range": {
            "earliest": min_date,
            "latest": max_date,
            "years_covered": f"{min_date[:4]} - {max_date[:4]}"
        },
        "sources": source_counts,
        "sectors_breakdown": sector_counts,
        "sentiment_distribution": label_counts,
        "psx_relevant_count": int(df['is_psx_relevant'].sum()),
        "psx_relevant_pct": round(float(df['is_psx_relevant'].mean()) * 100, 2),
        "mean_sentiment_score": round(float(df['sentiment_score'].mean()), 4),
        "generated_at": datetime.now().isoformat()
    }
    
    meta_path = os.path.join(BASE_DIR, "metadata", "collection_status.json")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved collection metadata status to {meta_path}", flush=True)
    
    # Mirror entire news data directory to root 'news data/'
    try:
        shutil.copytree(BASE_DIR, ROOT_MIRROR, dirs_exist_ok=True)
        print(f"Successfully mirrored news data to workspace root: {ROOT_MIRROR}/", flush=True)
    except Exception as e:
        print(f"Notice during root mirroring: {e}", flush=True)
        
    return summary

def main():
    skip_collect = "--skip-collect" in sys.argv
    if not skip_collect:
        print("Starting collection...", flush=True)
        run_collection()
    else:
        print("Skipping collection, processing existing raw files...", flush=True)
        
    df = process_and_analyze()
    summary = generate_sector_sentiment_indices(df)
    print("\nPIPELINE EXECUTION COMPLETE!", flush=True)
    if summary:
        print(f"Total Unique Articles: {summary['total_articles']}", flush=True)
        print(f"Historical Range: {summary['date_range']['earliest']} to {summary['date_range']['latest']}", flush=True)
        print(f"Sources: {summary['sources']}", flush=True)
        print(f"Sectors: {summary['sectors_breakdown']}", flush=True)
        print(f"Sentiment: {summary['sentiment_distribution']}", flush=True)

if __name__ == '__main__':
    main()
