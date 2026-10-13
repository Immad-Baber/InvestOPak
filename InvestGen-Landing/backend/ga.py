"""Deterministic genetic search over the complete technical-indicator family.

Fitness is computed on chronological validation folds inside the training segment.
The final chronological holdout is not consulted during evolution. Signals are generated
at close and the backtester applies them no earlier than the next session.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from . import data_loader, indicators, backtest

BOUNDS = {
    'rsi_period': (5, 30), 'rsi_lower': (15, 40), 'rsi_upper': (60, 85),
    'macd_fast': (5, 15), 'macd_slow': (20, 40), 'macd_signal': (4, 12),
    'ema_fast': (5, 50), 'ema_slow': (30, 200),
    'bb_period': (10, 40), 'bb_std_x10': (15, 30),
    'adx_period': (7, 25), 'adx_min': (12, 35),
    'atr_period': (7, 25), 'stoch_period': (7, 25), 'stoch_signal': (2, 7),
}
NUM = list(BOUNDS)
BITS = ['use_rsi', 'use_macd', 'use_ema', 'use_bb', 'use_adx', 'use_obv', 'use_atr', 'use_stoch']
MIN_ROWS = 260


def repair(g):
    x = {k: int(np.clip(round(float(g.get(k, lo))), lo, hi)) for k, (lo, hi) in BOUNDS.items()}
    x['macd_fast'] = min(x['macd_fast'], x['macd_slow'] - 1)
    x['ema_fast'] = min(x['ema_fast'], x['ema_slow'] - 1)
    if x['rsi_upper'] - x['rsi_lower'] < 20:
        x['rsi_upper'] = min(85, x['rsi_lower'] + 20)
        x['rsi_lower'] = min(x['rsi_lower'], x['rsi_upper'] - 20)
    for b in BITS:
        x[b] = int(bool(g.get(b, 1)))
    if not any(x[b] for b in BITS):
        x['use_ema'] = 1
    if not any(x[b] for b in ('use_rsi', 'use_macd', 'use_ema')):
        x['use_ema'] = 1
    return x


def _ohlcv(df):
    """Supply sensible OHLCV fallbacks for close-only research fixtures."""
    d = df.copy()
    if 'close' not in d: raise ValueError("price data requires a 'close' column")
    c = pd.to_numeric(d['close'], errors='coerce')
    if (c.dropna() <= 0).any(): raise ValueError('close prices must be positive')
    d['close'] = c
    for col, val in [('open', c), ('high', c), ('low', c), ('volume', pd.Series(1.0, index=d.index))]:
        if col not in d: d[col] = val
        else: d[col] = pd.to_numeric(d[col], errors='coerce').fillna(val)
    return d


def strategy(df, genome):
    d = _ohlcv(df); g = repair(genome); c = d.close
    votes = []
    if g['use_rsi']:
        r = indicators.rsi(c, g['rsi_period'])
        # Stateful oversold entry / overbought exit; neutral until enough history exists.
        active = False; arr = []
        for val in r:
            if not np.isfinite(val): active = False
            elif val < g['rsi_lower']: active = True
            elif val > g['rsi_upper']: active = False
            arr.append(float(active))
        votes.append(pd.Series(arr, index=d.index).where(r.notna()))
    if g['use_macd']:
        m = indicators.macd(c, g['macd_fast'], g['macd_slow'], g['macd_signal'])
        votes.append((m.macd > m.signal).astype(float).where(m[['macd', 'signal']].notna().all(axis=1)))
    if g['use_ema']:
        e = indicators.ema(c, g['ema_slow']); votes.append((c > e).astype(float).where(e.notna()))
    if g['use_bb']:
        bb = indicators.bollinger(c, g['bb_period'], g['bb_std_x10'] / 10)
        # Mean-reversion entry after a close back above lower band; avoid lookahead.
        votes.append((c > bb.lower).astype(float).where(bb.lower.notna()))
    if g['use_adx']:
        a = indicators.adx(d, g['adx_period'])
        votes.append(((a.adx >= g['adx_min']) & (a.plus_di > a.minus_di)).astype(float).where(a[['adx', 'plus_di', 'minus_di']].notna().all(axis=1)))
    if g['use_obv']:
        obv = indicators.obv(d); obv_mean = obv.rolling(20, min_periods=20).mean()
        votes.append((obv > obv_mean).astype(float).where(obv_mean.notna()))
    if g['use_atr']:
        a = indicators.atr(d, g['atr_period'])
        # ATR is a risk/volatility filter: vote only when volatility is not extreme.
        rel = a / c
        cap = rel.rolling(100, min_periods=30).quantile(.8)
        votes.append((rel <= cap).astype(float).where(cap.notna() & rel.notna()))
    if g['use_stoch']:
        st = indicators.stochastic(d, g['stoch_period'], g['stoch_signal'])
        votes.append(((st['k'] > st['d']) & (st['k'] < 85)).astype(float).where(st[['k', 'd']].notna().all(axis=1)))
    frame = pd.concat(votes, axis=1).replace([np.inf, -np.inf], np.nan)
    valid = frame.notna().all(axis=1)
    signal = (frame.fillna(0).sum(axis=1) >= (len(votes) / 2)).astype(float)
    return signal.where(valid, 0.0).rename('signal')


def _metrics(df, g, cost):
    return backtest.run_backtest(df, strategy(df, g), cost=cost)


def _folds(n, min_train, folds=3):
    # Validation slices are chronological, contiguous, and never overlap the future holdout.
    remaining = n - min_train
    if remaining < folds * 20: return [(min_train, n)] if remaining >= 20 else []
    width = remaining // folds
    return [(min_train + i * width, min_train + (i + 1) * width if i < folds - 1 else n) for i in range(folds)]


def optimize(df, pop=30, generations=20, seed=42, cost=backtest.DEFAULT_COST):
    d = _ohlcv(df).dropna(subset=['close']).sort_index()
    if len(d) < MIN_ROWS: raise ValueError(f'GA requires at least {MIN_ROWS} daily rows (320+ recommended for more validation folds); got {len(d)}')
    if pop < 4 or generations < 1: raise ValueError('population must be >=4 and generations >=1')
    if cost < 0 or cost >= 1: raise ValueError('cost must be in [0, 1)')
    split = int(len(d) * .7); train = d.iloc[:split]; test = d.iloc[split:]
    min_train = min(180, max(100, int(len(train) * 0.45)))
    folds = _folds(len(train), min_train, 3)
    if not folds: raise ValueError('not enough training rows to create chronological validation folds')
    rng = np.random.default_rng(seed)

    def random_g():
        g = {k: int(rng.integers(lo, hi + 1)) for k, (lo, hi) in BOUNDS.items()}
        g.update({b: int(rng.integers(0, 2)) for b in BITS}); return repair(g)

    def fitness(g):
        fold_metrics = []
        for start, end in folds:
            # Include past warm-up rows but score only the validation period.
            warm_start = max(0, start - 220); window = train.iloc[warm_start:end]
            sig = strategy(window, g)
            scored = window.iloc[start - warm_start:]
            scored_sig = sig.iloc[start - warm_start:]
            m = backtest.run_backtest(scored, scored_sig, cost=cost)
            if m['n_trades'] >= 2: fold_metrics.append(m)
        if not fold_metrics: return -10.0
        # Risk-adjusted objective with explicit drawdown, turnover and weak sample penalties.
        sharpe = float(np.median([m['sharpe'] for m in fold_metrics]))
        drawdown = float(np.median([abs(m['max_drawdown']) for m in fold_metrics]))
        trades = sum(m['n_trades'] for m in fold_metrics)
        exposure = float(np.mean([m['exposure'] for m in fold_metrics]))
        return sharpe - 1.5 * drawdown - 0.002 * trades - max(0, .05 - exposure) * 2

    population = [random_g() for _ in range(pop)]; history = []
    for gen in range(generations):
        scores = [fitness(g) for g in population]; order = np.argsort(scores)[::-1]
        history.append({'generation': gen + 1, 'best_fitness': float(scores[order[0]]), 'mean_fitness': float(np.mean(scores))})
        nextpop = [population[i].copy() for i in order[:2]]
        while len(nextpop) < pop:
            def tournament():
                ix = rng.choice(len(population), min(3, len(population)), replace=False)
                return population[max(ix, key=lambda i: scores[i])].copy()
            a, b = tournament(), tournament(); child = {}
            for k in NUM + BITS: child[k] = a[k] if rng.random() < .5 else b[k]
            for k, (lo, hi) in BOUNDS.items():
                if rng.random() < .2: child[k] = int(round(child[k] + rng.normal(0, .12 * (hi - lo))))
            for bit in BITS:
                if rng.random() < .08: child[bit] = 1 - child[bit]
            nextpop.append(repair(child))
        population = nextpop
    scores = [fitness(g) for g in population]; best = population[int(np.argmax(scores))]

    # Final holdout is evaluated once, only after genome selection is finished.
    candidates = {'ga': best}
    preset_genomes = {
        'short': {'rsi_period': 9, 'macd_fast': 8, 'macd_slow': 17, 'macd_signal': 9, 'ema_slow': 30},
        'medium': {'rsi_period': 14, 'macd_fast': 12, 'macd_slow': 26, 'macd_signal': 9, 'ema_slow': 50},
        'long': {'rsi_period': 21, 'macd_fast': 15, 'macd_slow': 39, 'macd_signal': 9, 'ema_slow': 200},
    }
    for name, partial in preset_genomes.items():
        g = {k: lo for k, (lo, hi) in BOUNDS.items()}; g.update(partial)
        g.update({'rsi_lower': 30, 'rsi_upper': 70, 'ema_fast': 20, 'use_rsi': 1, 'use_macd': 1, 'use_ema': 1,
                  'use_bb': 0, 'use_adx': 0, 'use_obv': 0, 'use_atr': 0, 'use_stoch': 0})
        candidates[name] = repair(g)
    results = {}
    for name, g in candidates.items():
        mtrain = _metrics(train, g, cost)
        # Test signal uses prior training rows for indicator warm-up, but test outcomes are scored separately.
        warm = d.iloc[max(0, split - 220):]
        sig_all = strategy(warm, g); offset = split - max(0, split - 220)
        test_sig = sig_all.iloc[offset:]
        mtest = backtest.run_backtest(test, test_sig, cost=cost)
        results[name] = {'genome': g, 'train': {k: v for k, v in mtrain.items() if k != 'equity_curve'},
                         'test': {k: v for k, v in mtest.items() if k != 'equity_curve'}}
    bh = backtest.buy_and_hold(test, cost=cost)
    results['buy_and_hold'] = {'test': {k: v for k, v in bh.items() if k != 'equity_curve'}}
    ga_ret = results['ga']['test']['total_return']; alternatives = [results[k]['test']['total_return'] for k in ('short', 'medium', 'long', 'buy_and_hold')]
    verdict = 'GA beat all fixed baselines on final holdout total return.' if ga_ret > max(alternatives) else 'GA did not beat every fixed baseline on final holdout return; do not prefer it solely because it was optimised.'
    return {'ticker': str(d.attrs.get('ticker', '')).upper(), 'seed': seed, 'fitness': 'median walk-forward Sharpe - drawdown/turnover penalties',
            'train_rows': len(train), 'test_rows': len(test), 'split_date': str(test.index[0]), 'validation_folds': [{'start': str(train.index[a]), 'end': str(train.index[b-1])} for a,b in folds],
            'holdout_used_during_search': False, 'cost_per_position_change': cost, 'history': history, 'best_genome': best,
            'best_fitness': float(max(scores)), 'results': results, 'verdict': verdict}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ticker', required=True); ap.add_argument('--generations', type=int, default=20); ap.add_argument('--pop', type=int, default=30); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--cost', type=float, default=backtest.DEFAULT_COST); a = ap.parse_args()
    df = data_loader.load_stock(a.ticker); df.attrs['ticker'] = a.ticker
    result = optimize(df, a.pop, a.generations, a.seed, a.cost)
    out = Path('docs/ga_results'); out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.ticker.upper()}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'history'}, indent=2))

if __name__ == '__main__': main()
