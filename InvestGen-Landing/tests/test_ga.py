import numpy as np, pandas as pd, pytest
from backend.ga import repair, optimize

def test_repair_constraints():
 for g in [{'macd_fast':40,'macd_slow':1,'rsi_lower':39,'rsi_upper':60,'use_rsi':0,'use_macd':0,'use_ema':0},{}]:
  x=repair(g); assert 5<=x['rsi_period']<=30; assert x['macd_fast']<x['macd_slow']; assert x['rsi_upper']-x['rsi_lower']>=20; assert any(x[b] for b in ('use_rsi','use_macd','use_ema'))

def test_too_little_data_clear_error():
 with pytest.raises(ValueError,match='at least 260'):
  optimize(pd.DataFrame({'close':np.arange(100)+10}),pop=4,generations=1)

def test_determinism_and_elitism():
 rng=np.random.default_rng(5); rets=rng.normal(.0005,.015,320); df=pd.DataFrame({'close':100*np.exp(np.cumsum(rets))})
 a=optimize(df,pop=6,generations=3,seed=42); b=optimize(df,pop=6,generations=3,seed=42)
 assert a['best_genome']==b['best_genome'] and a['history']==b['history']
 best=[x['best_fitness'] for x in a['history']]; assert all(y>=x for x,y in zip(best,best[1:]))

def test_genome_covers_all_indicator_families_and_respects_holdout():
 from backend.ga import BITS, strategy
 assert {'use_rsi','use_macd','use_ema','use_bb','use_adx','use_obv','use_atr','use_stoch'} == set(BITS)
 rng=np.random.default_rng(19); n=420; close=100*np.exp(np.cumsum(rng.normal(.0002,.01,n)))
 df=pd.DataFrame({'close':close,'high':close*1.01,'low':close*.99,'volume':rng.integers(100,10000,n)},index=pd.bdate_range('2020-01-01',periods=n))
 g=repair({k:hi for k,(lo,hi) in __import__('backend.ga',fromlist=['BOUNDS']).BOUNDS.items()})
 sig=strategy(df,g)
 assert len(sig)==len(df) and set(sig.dropna().unique()).issubset({0.0,1.0})
 result=optimize(df,pop=4,generations=1,seed=11)
 assert result['holdout_used_during_search'] is False
 assert len(result['validation_folds']) >= 1
 assert all('test' in result['results'][k] for k in ('ga','short','medium','long','buy_and_hold'))
