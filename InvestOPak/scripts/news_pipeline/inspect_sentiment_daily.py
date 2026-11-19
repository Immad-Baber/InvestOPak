import pandas as pd

df = pd.read_parquet('news data/sentiment_results/sector_sentiment_daily.parquet')
print('=== SECTOR DAILY SENTIMENT SUMMARY ===')
print('Total Sector-Day Rows:', len(df))
print(df.groupby('sector')[['article_count', 'avg_sentiment', 'bullish_count', 'bearish_count']].sum())

print('\n=== RECENT DAILY SECTOR SENTIMENT (SAMPLE) ===')
for i, r in df.head(10).iterrows():
    print(f"[{str(r['published_at'])[:10]}] Sector: {r['sector']} | Articles: {r['article_count']} | Score: {r['avg_sentiment']:.2f} | Bullish: {r['bullish_count']} | Bearish: {r['bearish_count']}")
