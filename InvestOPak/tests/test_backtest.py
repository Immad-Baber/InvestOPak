import numpy as np, pandas as pd
from backend.backtest import run_backtest

def frame(prices): return pd.DataFrame({'close':prices},index=pd.RangeIndex(len(prices)))
def test_zero_trades_zero_return_and_drawdown():
 m=run_backtest(frame([100,110,90,100]),pd.Series([0,0,0,0]))
 assert m['total_return']==0 and m['max_drawdown']==0 and m['n_trades']==0

def test_costs_reduce_return():
 d=frame([100,110,120,130,140]); s=pd.Series([1,1,1,1,1])
 assert run_backtest(d,s,cost=.01)['total_return'] < run_backtest(d,s,cost=0)['total_return']

def test_one_day_delay_prevents_tomorrow_signal_leak():
 d=frame([100,200,100,200,100]); # signal predicts next day's return, but is only active a day later
 signal=pd.Series([1,0,1,0,0]); m=run_backtest(d,signal,cost=0)
 assert m['total_return'] < 0 # predictive signal misses the move it predicts and enters one session later
 prefix=run_backtest(d.iloc[:4],signal.iloc[:4],cost=0)
 assert prefix['equity_curve'][:3]==m['equity_curve'][:3]

def test_hand_calculated_delayed_long():
 d=frame([100,110,121]); s=pd.Series([1,1,0]); m=run_backtest(d,s,cost=0)
 # signal at row 0 is delayed; only position row 1 earns close[1] -> close[2].
 assert np.isclose(m['total_return'],.1)
 assert np.allclose(m['equity_curve'],[1,1.1,1.1])
