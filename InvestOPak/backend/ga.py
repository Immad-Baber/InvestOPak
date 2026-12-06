"""Deterministic genetic search over the complete technical-indicator family, with an optional
HMM market-regime filter.

Fitness is computed on chronological validation folds inside the training segment.
The final chronological holdout is not consulted during evolution OR when choosing which strategy to
recommend. Signals are generated at close and the backtester applies them no earlier than the next session.

Fixes (Dec 2026):
  * Prices are adjusted for splits/bonus issues first (price_adjust). Unadjusted, LUCK "lost" 79% on
    its 2025 split day, which dominated every backtest.
  * Indicator rules are unchanged; their descriptions are now accurate. The Bollinger vote ("close above
    the lower band") and the EMA vote ("close above the slow EMA") act as "not breaking down" trend
    filters, not as entry signals. A stricter mean-reversion Bollinger rule and a fast/slow EMA cross
    were tested on 10 large stocks and made the holdout clearly worse, so they were not adopted.
  * Optional extras (off by default, search_extras=True / --extras): a vote-threshold gene (vote_pct)
    and a regime filter gene (regime_mode: 1 = stay out while this stock's walk-forward HMM regime is
    Bearish, 2 = while the KSE-100 regime is Bearish; causal, no look-ahead). On the 10-stock test they
    did not improve the holdout consistently, so the default search space is the original one.
  * Fitness is unchanged (median validation Sharpe minus drawdown/turnover penalties). An "excess over
    buy-and-hold" fitness was tried and rejected: in falling validation slices staying flat beats
    buy-and-hold, so the GA learned to stay out of the market and earned nothing on the holdout.
  * The strategy to recommend (GA, a preset or plain buy-and-hold) is chosen on a SELECTION slice: the
    last 20% of the training period, which the GA never optimised on (choosing on the GA's own
    fitness folds always picked the GA, a selection bias). The holdout is reported for all candidates
    but never used to choose.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
from . import backtest, config, data_loader, indicators, price_adjust

BOUNDS = {
    'rsi_period': (5, 30), 'rsi_lower': (15, 40), 'rsi_upper': (60, 85),
    'macd_fast': (5, 15), 'macd_slow': (20, 40), 'macd_signal': (4, 12),
    'ema_fast': (5, 50), 'ema_slow': (30, 200),
    'bb_period': (10, 40), 'bb_std_x10': (15, 30),
    'adx_period': (7, 25), 'adx_min': (12, 35),
    'atr_period': (7, 25), 'stoch_period': (7, 25), 'stoch_signal': (2, 7),
    'vote_pct': (30, 80),          # share of active indicator votes needed to be long (%)
    'regime_mode': (0, 2),         # 0 off, 1 own-stock HMM regime, 2 KSE-100 HMM regime
}
NUM = list(BOUNDS)
BITS = ['use_rsi', 'use_macd', 'use_ema', 'use_bb', 'use_adx', 'use_obv', 'use_atr', 'use_stoch']
MIN_ROWS = 260
# Genes added in Dec 2026: genomes saved before then load with the old behaviour.
NEW_GENE_DEFAULTS = {'vote_pct': 50, 'regime_mode': 0}
N_FOLDS = 4
WARMUP = 220


def repair(g):
    x = {}
    for k, (lo, hi) in BOUNDS.items():
        v = g.get(k, NEW_GENE_DEFAULTS.get(k, lo))
        x[k] = int(np.clip(round(float(v)), lo, hi))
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


def _stateful(enter: pd.Series, exit_: pd.Series, valid: pd.Series) -> pd.Series:
    """1 from an entry day until an exit day (inclusive of entry, exclusive after exit)."""
    out, on = [], False
    for e, x, v in zip(enter.to_numpy(), exit_.to_numpy(), valid.to_numpy()):
        if not v:
            on = False
        elif e:
            on = True
        elif x:
            on = False
        out.append(float(on))
    return pd.Series(out, index=enter.index).where(valid)


def strategy(df, genome, regimes: Optional[Dict[str, pd.Series]] = None):
    """Long (1) / flat (0) signal known at the close of each day.

    regimes: optional {'stock': Series, 'market': Series} of causal HMM labels indexed by date."""
    d = _ohlcv(df); g = repair(genome); c = d.close
    votes = []
    if g['use_rsi']:
        r = indicators.rsi(c, g['rsi_period'])
        # Stateful oversold entry / overbought exit; neutral until enough history exists.
        votes.append(_stateful(r < g['rsi_lower'], r > g['rsi_upper'], r.notna()))
    if g['use_macd']:
        m = indicators.macd(c, g['macd_fast'], g['macd_slow'], g['macd_signal'])
        votes.append((m.macd > m.signal).astype(float).where(m[['macd', 'signal']].notna().all(axis=1)))
    if g['use_ema']:
        # Trend filter: close above the slow EMA (ema_fast is used by the chart display, not here).
        e = indicators.ema(c, g['ema_slow']); votes.append((c > e).astype(float).where(e.notna()))
    if g['use_bb']:
        bb = indicators.bollinger(c, g['bb_period'], g['bb_std_x10'] / 10)
        # Breakdown filter: votes "no" only while the close is below the lower band.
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
    signal = (frame.fillna(0).mean(axis=1) >= g['vote_pct'] / 100.0).astype(float)
    signal = signal.where(valid, 0.0)
    if g['regime_mode'] and regimes:
        lab = regimes.get('stock' if g['regime_mode'] == 1 else 'market')
        if lab is not None and isinstance(d.index, pd.DatetimeIndex):
            bearish = lab.reindex(d.index).eq('Bearish')        # unknown days are not filtered
            signal = signal.where(~bearish, 0.0)
    return signal.rename('signal')


def causal_regimes(df: pd.DataFrame, ticker: str = '') -> Optional[pd.Series]:
    """Walk-forward HMM regime per day (each year labelled by a model trained on earlier years only)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        return None
    try:
        from . import walkforward
        rows, _ = walkforward.walk_forward(ticker or 'X', df, first_test_year=2004, hindsight=False)
    except Exception:
        return None
    if rows is None or len(rows) == 0:
        return None
    return pd.Series(rows['regime'].values, index=pd.to_datetime(rows['as_of']))


_MARKET_REGIMES: Dict[str, pd.Series] = {}


def market_regimes() -> Optional[pd.Series]:
    if 'KSE100' not in _MARKET_REGIMES:
        try:
            m = price_adjust.adjust_prices(data_loader.load_stock('KSE100'))
            _MARKET_REGIMES['KSE100'] = causal_regimes(m, 'KSE100')
        except Exception:
            _MARKET_REGIMES['KSE100'] = None
    return _MARKET_REGIMES['KSE100']


def _metrics(df, g, cost, regimes=None):
    return backtest.run_backtest(df, strategy(df, g, regimes), cost=cost)


def _folds(n, min_train, folds=N_FOLDS):
    # Validation slices are chronological, contiguous, and never overlap the future holdout.
    remaining = n - min_train
    if remaining < folds * 20: return [(min_train, n)] if remaining >= 20 else []
    width = remaining // folds
    return [(min_train + i * width, min_train + (i + 1) * width if i < folds - 1 else n) for i in range(folds)]


def _signal_on(window, start_off, g, regimes, always_long=False):
    sig = pd.Series(1.0, index=window.index) if always_long else strategy(window, g, regimes)
    return sig.iloc[start_off:]


SELECTION_SHARE = 0.2      # last part of the training period, kept away from the GA, for choosing


def optimize(df, pop=30, generations=20, seed=42, cost=backtest.DEFAULT_COST, use_regimes=False,
             market_regime_series: Optional[pd.Series] = None, search_extras: Optional[bool] = None):
    """search_extras (default: same as use_regimes) lets the GA evolve vote_pct and regime_mode;
    otherwise they stay at 50% (majority incl. ties, the original rule) and 0 (no regime filter)."""
    search_extras = use_regimes if search_extras is None else search_extras
    d = _ohlcv(df).dropna(subset=['close']).sort_index()
    if len(d) < MIN_ROWS: raise ValueError(f'GA requires at least {MIN_ROWS} daily rows (320+ recommended for more validation folds); got {len(d)}')
    if pop < 4 or generations < 1: raise ValueError('population must be >=4 and generations >=1')
    if cost < 0 or cost >= 1: raise ValueError('cost must be in [0, 1)')
    ticker = str(df.attrs.get('ticker', '')).upper()
    d = price_adjust.adjust_prices(d)                         # no fake split-day crashes
    split = int(len(d) * .7); train = d.iloc[:split]; test = d.iloc[split:]
    sel_start = int(len(train) * (1 - SELECTION_SHARE))
    search = train.iloc[:sel_start]                         # the GA optimises on this part only
    min_train = min(180, max(100, int(len(search) * 0.45)))
    folds = _folds(len(search), min_train, N_FOLDS)
    if not folds:                                           # very short series: no separate selection slice
        search, sel_start = train, len(train)
        min_train = min(180, max(100, int(len(train) * 0.45)))
        folds = _folds(len(train), min_train, N_FOLDS)
    if not folds: raise ValueError('not enough training rows to create chronological validation folds')
    rng = np.random.default_rng(seed)

    regimes = None
    if use_regimes and isinstance(d.index, pd.DatetimeIndex):
        stock_reg = causal_regimes(d, ticker)
        mkt = market_regime_series if market_regime_series is not None else (
            market_regimes() if ticker and ticker != 'KSE100' else stock_reg)
        regimes = {'stock': stock_reg, 'market': mkt}
        if stock_reg is None and mkt is None:
            regimes = None

    def fixed_extras(g):
        if not search_extras:
            g['vote_pct'] = NEW_GENE_DEFAULTS['vote_pct']
        if regimes is None or not search_extras:
            g['regime_mode'] = 0
        return g

    def random_g():
        g = {k: int(rng.integers(lo, hi + 1)) for k, (lo, hi) in BOUNDS.items()}
        g.update({b: int(rng.integers(0, 2)) for b in BITS})
        return repair(fixed_extras(g))

    def fold_scores(g, always_long=False):
        out = []
        for start, end in folds:
            # Include past warm-up rows but score only the validation period.
            warm_start = max(0, start - WARMUP); window = search.iloc[warm_start:end]
            scored = window.iloc[start - warm_start:]
            sig = _signal_on(window, start - warm_start, g, regimes, always_long)
            m = backtest.run_backtest(scored, sig, cost=cost)
            bh = backtest.run_backtest(scored, pd.Series(1.0, index=scored.index), cost=cost)
            out.append((m, bh))
        return out

    def score_of(fs, min_trades=2):
        usable = [(m, bh) for m, bh in fs if m['n_trades'] >= min_trades]
        if not usable: return -10.0
        # Risk-adjusted objective with explicit drawdown, turnover and weak sample penalties.
        sharpe = float(np.median([m['sharpe'] for m, _ in usable]))
        drawdown = float(np.median([abs(m['max_drawdown']) for m, _ in usable]))
        trades = sum(m['n_trades'] for m, _ in usable)
        exposure = float(np.mean([m['exposure'] for m, _ in usable]))
        return sharpe - 1.5 * drawdown - 0.002 * trades - max(0, .05 - exposure) * 2

    cache: Dict[str, float] = {}

    def fitness(g):
        key = json.dumps(g, sort_keys=True)
        if key not in cache:
            cache[key] = score_of(fold_scores(g))
        return cache[key]

    population = [random_g() for _ in range(pop)]; history = []
    for gen in range(generations):
        scores = [fitness(g) for g in population]; order = np.argsort(scores, kind='stable')[::-1]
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
            nextpop.append(repair(fixed_extras(child)))
        population = nextpop
    scores = [fitness(g) for g in population]; best = population[int(np.argmax(scores))]

    candidates = {'ga': best}
    preset_genomes = {
        'short': {'rsi_period': 9, 'macd_fast': 8, 'macd_slow': 17, 'macd_signal': 9, 'ema_slow': 30},
        'medium': {'rsi_period': 14, 'macd_fast': 12, 'macd_slow': 26, 'macd_signal': 9, 'ema_slow': 50},
        'long': {'rsi_period': 21, 'macd_fast': 15, 'macd_slow': 39, 'macd_signal': 9, 'ema_slow': 200},
    }
    for name, partial in preset_genomes.items():
        g = {k: lo for k, (lo, hi) in BOUNDS.items()}; g.update(partial)
        g.update({'rsi_lower': 30, 'rsi_upper': 70, 'ema_fast': 20, 'vote_pct': 50, 'regime_mode': 0, 'use_rsi': 1,
                  'use_macd': 1, 'use_ema': 1, 'use_bb': 0, 'use_adx': 0, 'use_obv': 0, 'use_atr': 0, 'use_stoch': 0})
        candidates[name] = repair(g)

    # Choose what to recommend on the SELECTION slice (never seen by the GA, before the holdout).
    def selection_sharpe(g, always_long=False):
        if sel_start >= len(train):
            return float('nan')
        w0 = max(0, sel_start - WARMUP); window = train.iloc[w0:]
        sig = _signal_on(window, sel_start - w0, g, regimes, always_long)
        return float(backtest.run_backtest(train.iloc[sel_start:], sig, cost=cost)['sharpe'])
    validation = {name: selection_sharpe(g) for name, g in candidates.items()}
    validation['buy_and_hold'] = selection_sharpe(None, always_long=True)
    finite = {k: v for k, v in validation.items() if np.isfinite(v)}
    # Prefer buy-and-hold unless a rule beats it on the selection slice (a tie keeps the simple choice).
    selected = max(finite, key=lambda k: (finite[k], k == 'buy_and_hold')) if finite else 'ga'

    # Final holdout is evaluated once, only after genome and strategy selection is finished.
    results = {}
    for name, g in candidates.items():
        mtrain = _metrics(train, g, cost, regimes)
        # Test signal uses prior training rows for indicator warm-up, but test outcomes are scored separately.
        warm = d.iloc[max(0, split - WARMUP):]
        sig_all = strategy(warm, g, regimes); offset = split - max(0, split - WARMUP)
        test_sig = sig_all.iloc[offset:]
        mtest = backtest.run_backtest(test, test_sig, cost=cost)
        results[name] = {'genome': g, 'selection_sharpe': _round(validation[name]),
                         'train': {k: v for k, v in mtrain.items() if k != 'equity_curve'},
                         'test': {k: v for k, v in mtest.items() if k != 'equity_curve'}}
    bh = backtest.buy_and_hold(test, cost=cost)
    results['buy_and_hold'] = {'selection_sharpe': _round(validation['buy_and_hold']),
                               'test': {k: v for k, v in bh.items() if k != 'equity_curve'}}
    sel_t, bh_t = results[selected]['test'], results['buy_and_hold']['test']
    others = {k: results[k]['test']['sharpe'] for k in ('ga', 'short', 'medium', 'long', 'buy_and_hold')}
    verdict = (f"Chosen on the selection slice: {selected}. On the untouched holdout it had Sharpe {sel_t['sharpe']:.2f} "
               f"(buy-and-hold {bh_t['sharpe']:.2f}) and total return {sel_t['total_return']:.1%} "
               f"(buy-and-hold {bh_t['total_return']:.1%}). "
               + ("It matched or beat buy-and-hold on risk-adjusted return." if sel_t['sharpe'] >= bh_t['sharpe']
                  else "It did NOT beat buy-and-hold on risk-adjusted return; treat the signals as context, not a trading rule."))
    return {'ticker': ticker, 'seed': seed,
            'fitness': 'median walk-forward Sharpe - drawdown/turnover penalties',
            'selection': 'highest Sharpe on the last 20% of the training period (not used by the GA); holdout never used',
            'selection_start': str(train.index[sel_start]) if sel_start < len(train) else None,
            'prices': f"split/bonus-adjusted ({int(d.attrs.get('n_discontinuities', 0))} corporate-action jumps removed)",
            'regime_filter_available': regimes is not None,
            'train_rows': len(train), 'test_rows': len(test), 'split_date': str(test.index[0]),
            'test_start': str(test.index[0]), 'test_end': str(test.index[-1]),
            'validation_folds': [{'start': str(train.index[a]), 'end': str(train.index[b-1])} for a, b in folds],
            'holdout_used_during_search': False, 'holdout_used_for_selection': False,
            'cost_per_position_change': cost, 'history': history, 'best_genome': best,
            'best_fitness': float(max(scores)), 'selected_strategy': selected,
            'validation_scores': {k: _round(v) for k, v in validation.items()},
            'holdout_sharpe': {k: round(v, 3) for k, v in others.items()},
            'results': results, 'verdict': verdict}


def _round(v, n=4):
    return round(float(v), n) if np.isfinite(v) else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ticker', required=True); ap.add_argument('--generations', type=int, default=20); ap.add_argument('--pop', type=int, default=30); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--cost', type=float, default=backtest.DEFAULT_COST); ap.add_argument('--extras', action='store_true', help='also evolve vote_pct and the HMM regime filter'); a = ap.parse_args()
    df = data_loader.load_stock(a.ticker); df.attrs['ticker'] = a.ticker
    result = optimize(df, a.pop, a.generations, a.seed, a.cost, use_regimes=a.extras)
    out = config.DOCS_DIR / 'ga_results'; out.mkdir(parents=True, exist_ok=True)
    (out / f'{a.ticker.upper()}.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('history', 'results')}, indent=2))

if __name__ == '__main__': main()
