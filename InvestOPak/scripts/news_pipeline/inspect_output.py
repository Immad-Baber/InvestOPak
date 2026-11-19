import pandas as pd

df = pd.read_parquet('news data/processed/master_news_corpus.parquet')
print('=== MASTER NEWS CORPUS SCHEMA & SUMMARY ===')
print('Total Records:', len(df))
print('Columns:', df.columns.tolist())

print('\n=== SAMPLE ROWS ===')
for i, r in df.head(5).iterrows():
    print(f"[{str(r['published_at'])[:10]}] [{r['source']}] [{r['primary_sector']}]")
    print(f"  Headline: {r['headline']}")
    print(f"  Sentiment: {r['sentiment_label']} (Score: {r['sentiment_score']})")
    print(f"  Tickers: {r['tickers']} | Sectors: {r['all_sectors']}")
    print("---")

print('\n=== OLDEST ARTICLES (2002-2005 ERA) ===')
for i, r in df.tail(5).iterrows():
    print(f"[{str(r['published_at'])[:10]}] [{r['source']}] [{r['primary_sector']}]")
    print(f"  Headline: {r['headline']}")
    print(f"  Sentiment: {r['sentiment_label']} (Score: {r['sentiment_score']})")
    print("---")
