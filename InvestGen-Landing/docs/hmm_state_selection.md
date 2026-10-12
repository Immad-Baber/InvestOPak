# HMM state-count selection

BIC/AIC are in-sample criteria, not proof of predictive performance. Lower is preferred.

| Ticker | States | Log likelihood | Parameters | BIC | AIC |
|---|---:|---:|---:|---:|---:|
| LUCK | 2 | -12672.82 | 15 | 25468.58 | 25375.64 |
| LUCK | 3 | -11887.52 | 26 | 23988.14 | 23827.04 |
| LUCK | 4 | -10765.13 | 39 | 21849.92 | 21608.27 |

*Free-parameter count uses (k−1) start probabilities + k(k−1) transitions + k×d means + k×d diagonal variances. AIC/BIC are computed by hmmlearn.

Interpretation notes: fill this paragraph after reviewing the actual results. Three states are retained for interpretable bullish/sideways/bearish output unless validation evidence justifies a change.
