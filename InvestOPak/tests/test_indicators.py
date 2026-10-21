import numpy as np, pandas as pd
from backend import indicators

def test_rsi_known_direction_and_bounds():
 up=pd.Series(np.arange(1,80,dtype=float)); down=up.iloc[::-1].reset_index(drop=True)
 assert indicators.rsi(up,14).iloc[-1]==100
 assert indicators.rsi(down,14).iloc[-1]<1e-6

def test_macd_histogram_and_bollinger_order():
 close=pd.Series(np.linspace(20,80,100)+np.sin(np.arange(100)))
 m=indicators.macd(close); assert np.allclose((m.macd-m.signal).dropna(),m["hist"].dropna())
 b=indicators.bollinger(close).dropna(); assert ((b.upper>=b.mid)&(b.mid>=b.lower)).all()
