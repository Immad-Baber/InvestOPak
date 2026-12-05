"""Expanding-window evaluation of regime characterisation against SMA200."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import config, data_loader, regime, storage

SIDEWAYS_BAND=0.03

def is_hit(label, forward_return):
 if label=='Bullish': return forward_return > 0
 if label=='Bearish': return forward_return < 0
 return abs(forward_return) < SIDEWAYS_BAND

def evaluate(ticker, df, years=5, step=20, horizon=20, log=False):
 if step<1 or horizon<1: raise ValueError('step and horizon must be positive')
 df=df.sort_index(); end=df.index[-1]; start=end-pd.DateOffset(years=years); eligible=np.flatnonzero((df.index>=start)&(df.index < end))
 eligible=eligible[eligible+horizon < len(df)]
 if len(eligible)==0: raise ValueError('not enough data for the requested years and forward horizon')
 eligible=eligible[::step]; rows=[]; sma=df.close.rolling(200,min_periods=200).mean()
 for i in eligible:
  asof=df.index[i]; result=regime.detect(ticker,df.iloc[:i+1],asof=asof)
  label=str(result['labels'].iloc[-1]); conf=float(result['conf'].iloc[-1]); fwd=float(df.close.iloc[i+horizon]/df.close.iloc[i]-1)
  base='Bullish' if pd.notna(sma.iloc[i]) and df.close.iloc[i]>sma.iloc[i] else 'Bearish'
  rows.append({'as_of':asof.strftime('%Y-%m-%d'),'regime':label,'confidence':conf,'forward_return':fwd,'hit':bool(is_hit(label,fwd)),'baseline':base,'baseline_hit':bool(is_hit(base,fwd))})
  if log: storage.log_prediction(ticker,asof.strftime('%Y-%m-%d'),label,conf,fwd,int(is_hit(label,fwd)),1,'walkforward')
 def summarize(key,hit_key):
  subset=[r for r in rows if r['regime' if key=='hmm' else 'baseline'] in regime.LABELS]
  out={}
  for lab in regime.LABELS:
   vals=[r for r in subset if r['regime' if key=='hmm' else 'baseline']==lab]
   out[lab]={'n':len(vals),'mean_forward_return_pct':round(100*float(np.mean([v['forward_return'] for v in vals])),3) if vals else None,'hit_rate_pct':round(100*float(np.mean([v[hit_key] for v in vals])),2) if vals else None}
  flips=sum(a[key_field]!=b[key_field] for a,b in zip(rows,rows[1:])) if (key_field:='regime' if key=='hmm' else 'baseline') else 0
  return {'per_regime':out,'overall_hit_rate_pct':round(100*np.mean([r[hit_key] for r in rows]),2),'flip_rate_per_100_steps':round(100*flips/max(1,len(rows)-1),2)}
 return {'ticker':ticker.upper(),'method':'expanding-window as-of fit; future prices used only for outcomes','step':step,'horizon':horizon,'observations':len(rows),'hmm':summarize('hmm','hit'),'sma200':summarize('sma200','baseline_hit'),'rows':rows}

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--ticker',required=True); ap.add_argument('--years',type=int,default=5); ap.add_argument('--step',type=int,default=20); ap.add_argument('--horizon',type=int,default=20); ap.add_argument('--log',action='store_true'); a=ap.parse_args()
 df=data_loader.load_stock(a.ticker); result=evaluate(a.ticker,df,a.years,a.step,a.horizon,a.log)
 out=config.DOCS_DIR/'eval_regime'; out.mkdir(parents=True,exist_ok=True); (out/f'{a.ticker.upper()}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8'); print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__': main()
