"""Compare Gaussian HMM state counts with AIC/BIC; never silently force the winner."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from . import data_loader, regime, config


def compare(df, states=(2, 3, 4), seeds=None):
    from hmmlearn.hmm import GaussianHMM
    feats = regime._features(df)
    if len(feats) < config.MIN_HISTORY_ROWS - 20:
        raise ValueError(f"need more history; got {len(feats)} feature rows")
    raw = feats.values
    X = (raw - raw.mean(axis=0)) / (raw.std(axis=0) + 1e-9)
    rows=[]
    for k in states:
        best=None
        for seed in (seeds or config.HMM_SEEDS):
            model=GaussianHMM(n_components=int(k), covariance_type="diag", n_iter=200, tol=1e-3,
                              min_covar=1e-3, random_state=int(seed), init_params="mc", params="stmc")
            model.startprob_ = np.full(int(k), 1.0 / int(k))
            trans = np.full((int(k), int(k)), 0.1 / (int(k) - 1))
            np.fill_diagonal(trans, 0.9)
            model.transmat_ = trans
            model.fit(X); ll=float(model.score(X))
            if best is None or ll > best["log_likelihood"]:
                best={"states":int(k),"seed":int(seed),"log_likelihood":ll,
                      "n_parameters":int((int(k)-1) + int(k)*(int(k)-1) + 2*int(k)*X.shape[1]),
                      "bic":float(model.bic(X)),"aic":float(model.aic(X))}
        rows.append(best)
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--ticker'); ap.add_argument('--tickers', nargs='+'); ap.add_argument('--states', nargs='+', type=int, default=[2,3,4])
    a=ap.parse_args(); tickers=a.tickers or ([a.ticker] if a.ticker else [])
    if not tickers: ap.error('provide --ticker X or --tickers X Y')
    all_rows=[]
    for t in tickers:
        rows=compare(data_loader.load_stock(t),a.states)
        all_rows += [{"ticker":t,**r} for r in rows]
        print(t, json.dumps(rows, indent=2))
    out=config.DOCS_DIR; out.mkdir(parents=True, exist_ok=True)
    lines=['# HMM state-count selection','', 'BIC/AIC are in-sample criteria, not proof of predictive performance. Lower is preferred.', '', '| Ticker | States | Log likelihood | Parameters | BIC | AIC |','|---|---:|---:|---:|---:|---:|']
    for r in all_rows: lines.append(f"| {r['ticker']} | {r['states']} | {r['log_likelihood']:.2f} | {r['n_parameters']} | {r['bic']:.2f} | {r['aic']:.2f} |")
    lines += ['', '*Free-parameter count uses (k−1) start probabilities + k(k−1) transitions + k×d means + k×d diagonal variances. AIC/BIC are computed by hmmlearn.', '', 'Interpretation notes: fill this paragraph after reviewing the actual results. Three states are retained for interpretable bullish/sideways/bearish output unless validation evidence justifies a change.']
    (out/'hmm_state_selection.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__': main()
