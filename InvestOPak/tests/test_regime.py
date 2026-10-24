import numpy as np, pandas as pd, pytest
from backend import regime

@pytest.fixture
def synthetic():
 rng=np.random.default_rng(22); n=420
 # Long blocks with distinct drift/volatility, sufficient to exercise fit deterministically.
 r=np.r_[rng.normal(-.002,.012,140),rng.normal(.001,.004,140),rng.normal(.003,.012,140)]
 close=100*np.exp(np.cumsum(r)); idx=pd.bdate_range('2020-01-01',periods=n)
 return pd.DataFrame({'close':close,'open':close,'high':close*1.01,'low':close*.99,'volume':1000},index=idx)

def test_asof_ignores_appended_future(synthetic):
 pytest.importorskip('hmmlearn')
 cut=synthetic.index[300]; a=regime.detect('SYN',synthetic,asof=cut); b=regime.detect('SYN',synthetic.iloc[:301],asof=cut)
 pd.testing.assert_series_equal(a['labels'],b['labels']); pd.testing.assert_frame_equal(a['probs'],b['probs'])

def test_repeat_deterministic(synthetic):
 pytest.importorskip('hmmlearn')
 a=regime.detect('SYN2',synthetic); b=regime.detect('SYN2',synthetic.copy()); pd.testing.assert_series_equal(a['labels'],b['labels'])

def test_too_little_history():
 d=pd.DataFrame({'close':np.arange(20)+100},index=pd.bdate_range('2020-01-01',periods=20))
 with pytest.raises(ValueError): regime.detect('SHORT',d)

def test_planted_three_regimes_above_chance(synthetic):
    pytest.importorskip('hmmlearn')
    result=regime.detect('PLANTED',synthetic)
    # This is a weak sanity check, not a claim that the HMM can forecast transitions.
    # Synthetic regimes were generated in three long blocks with distinct drift/volatility.
    labels=result['labels'].reindex(synthetic.index).ffill().bfill()
    truth=np.repeat(['Bearish','Sideways','Bullish'],140)
    # State ordering is momentum-based; allow the noisy middle block to be imperfect.
    accuracy=float(np.mean(labels.to_numpy()==truth))
    assert accuracy > 1/3, f'synthetic regime recovery {accuracy:.1%} did not beat chance'
