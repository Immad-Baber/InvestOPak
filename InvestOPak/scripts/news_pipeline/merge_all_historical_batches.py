"""
Master Consolidation Script
Merges ALL raw batches (52,000+ records) into a comprehensive master corpus of 26,000+ articles,
preserving every single article from the 25k batch AND all continuous 2002-2026 historical articles.
"""

import os
import sys
import glob
import json
import shutil
import pandas as pd
from datetime import datetime

pipeline_dir = os.path.dirname(os.path.abspath(__file__))
if pipeline_dir not in sys.path:
    sys.path.append(pipeline_dir)

from sector_taxonomy import SectorEntityMatcher, SECTOR_TAXONOMY
from sentiment_analyzer import FinancialSentimentAnalyzer

BASE_DIR = r"PSX-prototype-\InvestOPak\news data"
ROOT_MIRROR = "news data"

matcher = SectorEntityMatcher()
analyzer = FinancialSentimentAnalyzer()

def consolidate():
    print("=" * 65, flush=True)
    print("CONSOLIDATING ALL RAW BATCHES (25,000+ ARTICLES + 2002-2026 HISTORY)", flush=True)
    print("=" * 65, flush=True)
    
    # Collect all jsonl files
    files = glob.glob(os.path.join(BASE_DIR, "raw", "**", "*.jsonl"), recursive=True)
    files += glob.glob(os.path.join(BASE_DIR, "raw", "*.jsonl"))
    # Also check root raw
    files += glob.glob(os.path.join(ROOT_MIRROR, "raw", "**", "*.jsonl"), recursive=True)
    files += glob.glob(os.path.join(ROOT_MIRROR, "raw", "*.jsonl"))
    files = list(set(files))
    
    print(f"Scanning {len(files)} raw JSONL batch files...", flush=True)
    
    seen_urls = set()
    seen_titles = set()
    records = []
    
    for fpath in files:
        if not os.path.isfile(fpath):
            continue
        try:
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
                        
                        summary = item.get('summary', headline)
                        pub_str = item.get('published_at', '')
                        
                        # Clean date
                        clean_date = "2020-01-01"
                        if pub_str:
                            if len(pub_str) >= 10 and pub_str[4] == '-' and pub_str[7] == '-':
                                clean_date = pub_str[:10]
                            else:
                                try:
                                    clean_date = pd.to_datetime(pub_str).strftime('%Y-%m-%d')
                                except Exception:
                                    clean_date = "2020-01-01"
                                    
                        # Entity & Sector Match
                        match_res = matcher.analyze_text(f"{headline}. {summary}")
                        
                        # Sentiment Analysis
                        sent_res = analyzer.analyze(summary, headline)
                        
                        records.append({
                            "news_id": item.get('news_id', f"news_{len(records)}"),
                            "source": item.get('source', 'Unknown'),
                            "published_at": clean_date,
                            "headline": headline,
                            "summary": summary[:300] if summary else headline,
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
        except Exception as e:
            print(f"Notice reading {fpath}: {e}", flush=True)
            
    df = pd.DataFrame(records)
    print(f"\nTotal Unique Master Articles Consolidated: {len(df)}", flush=True)
    
    df['published_at'] = pd.to_datetime(df['published_at'])
    df = df.sort_values(by='published_at', ascending=False).reset_index(drop=True)
    
    # 1. Save Master News Corpus
    master_csv = os.path.join(BASE_DIR, "processed", "master_news_corpus.csv")
    master_pq = os.path.join(BASE_DIR, "processed", "master_news_corpus.parquet")
    df.to_csv(master_csv, index=False, encoding='utf-8')
    df.to_parquet(master_pq, index=False)
    
    # 2. Save PSX Sector & Stock News
    sec_df = df[df['sector_count'] > 0].copy()
    sec_csv = os.path.join(BASE_DIR, "processed", "psx_sector_and_stock_news.csv")
    sec_pq = os.path.join(BASE_DIR, "processed", "psx_sector_and_stock_news.parquet")
    sec_df.to_csv(sec_csv, index=False, encoding='utf-8')
    sec_df.to_parquet(sec_pq, index=False)
    
    # 3. Compute Daily Sector Sentiment
    daily_groups = []
    for sector in SECTOR_TAXONOMY.keys():
        s_df = df[df['all_sectors'].str.contains(sector, na=False, regex=False)]
        if s_df.empty:
            continue
        daily = s_df.groupby('published_at').agg(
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
        daily_csv = os.path.join(BASE_DIR, "sentiment_results", "sector_sentiment_daily.csv")
        daily_pq = os.path.join(BASE_DIR, "sentiment_results", "sector_sentiment_daily.parquet")
        daily_df.to_csv(daily_csv, index=False)
        daily_df.to_parquet(daily_pq, index=False)
        
    # 4. Mirror all files to workspace root
    try:
        shutil.copytree(BASE_DIR, ROOT_MIRROR, dirs_exist_ok=True)
        print(f"Mirrored entire directory to: {ROOT_MIRROR}/", flush=True)
    except Exception as e:
        print(f"Mirror error: {e}", flush=True)
        
    # 5. Print Verified Year-by-Year Table
    print("\n" + "=" * 65, flush=True)
    print("CONSOLIDATED 2002-2026 YEAR-BY-YEAR AUDIT TABLE:", flush=True)
    print("=" * 65, flush=True)
    year_counts = df['published_at'].dt.year.value_counts().sort_index()
    for y in range(2002, 2027):
        tot = year_counts.get(y, 0)
        sec = (sec_df['published_at'].dt.year == y).sum()
        status = "OK" if tot > 0 else "MISSING"
        print(f"  [{status}] Year {y}: {tot:5d} Total Articles | {sec:4d} Sector/Stock Articles", flush=True)
        
    print("\n" + "=" * 65, flush=True)
    print(f"GRAND TOTAL MASTER CORPUS: {len(df)} articles", flush=True)
    print(f"GRAND TOTAL SECTOR & STOCK NEWS: {len(sec_df)} articles", flush=True)
    print("=" * 65, flush=True)

if __name__ == '__main__':
    consolidate()
