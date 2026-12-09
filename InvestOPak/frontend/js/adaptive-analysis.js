(function () {
  const byId = id => document.getElementById(id);
  const INDICATOR_LABELS = {
    ema: 'EMA', sma: 'SMA', rsi: 'RSI', macd: 'MACD',
    bb: 'Bollinger Bands', atr: 'ATR', adx: 'ADX', stoch: 'Stochastic', obv: 'OBV'
  };
  const DEFAULT_PERIODS = { ema: 20, sma: 50, rsi: 14, macd: 12, bb: 20, atr: 14, adx: 14, stoch: 14, obv: 14 };
  const OVERLAY_IDS = new Set(['ema', 'sma', 'bb']);
  const EMA_COLORS = ['#2563eb', '#f59e0b', '#06b6d4', '#ec4899'];
  const SMA_COLORS = ['#10b981', '#a855f7', '#0ea5e9', '#f97316'];
  const defaults = () => [{ id: 'ema', period: 20 }, { id: 'sma', period: 50 }];

  let configured = defaults();
  let lineSeries = [];
  let oscCharts = [];
  let mainSyncUnsub = null;
  let syncingRange = false;

  const fmt = (n, digits = 2) => Number.isFinite(Number(n)) ? Number(n).toFixed(digits) : '—';
  const fmtVol = (n) => {
    const v = Number(n);
    if (!Number.isFinite(v)) return '—';
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + 'B';
    if (a >= 1e6) return (v / 1e6).toFixed(2) + 'M';
    if (a >= 1e3) return (v / 1e3).toFixed(1) + 'K';
    return v.toFixed(0);
  };
  const safe = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  // Full price history comes from the fast /candles endpoint; the analysis payload only carries the latest bar.
  const getCandles = () => window.investOPakCandleData || window.investOPakAnalysis?.candles || [];
  const lastFinite = (arr) => {
    for (let i = arr.length - 1; i >= 0; i--) {
      if (arr[i] != null && Number.isFinite(Number(arr[i]))) return Number(arr[i]);
    }
    return null;
  };

  function sma(values, n) {
    return values.map((_, i) => i + 1 < n ? null : values.slice(i - n + 1, i + 1).reduce((a, b) => a + b, 0) / n);
  }

  function ema(values, n) {
    const out = Array(values.length).fill(null);
    if (values.length < n) return out;
    let prev = values.slice(0, n).reduce((a, b) => a + b, 0) / n;
    out[n - 1] = prev;
    const k = 2 / (n + 1);
    for (let i = n; i < values.length; i++) {
      prev = values[i] * k + prev * (1 - k);
      out[i] = prev;
    }
    return out;
  }

  function bollinger(values, n, k = 2) {
    const mid = sma(values, n);
    const upper = Array(values.length).fill(null);
    const lower = Array(values.length).fill(null);
    for (let i = n - 1; i < values.length; i++) {
      const m = mid[i];
      if (m == null) continue;
      let variance = 0;
      for (let j = i - n + 1; j <= i; j++) variance += (values[j] - m) ** 2;
      const sd = Math.sqrt(variance / n);
      upper[i] = m + k * sd;
      lower[i] = m - k * sd;
    }
    return { upper, mid, lower };
  }

  function rsi(values, n) {
    const out = Array(values.length).fill(null);
    if (values.length <= n) return out;
    let gain = 0, loss = 0;
    for (let i = 1; i <= n; i++) {
      const d = values[i] - values[i - 1];
      gain += Math.max(0, d);
      loss += Math.max(0, -d);
    }
    gain /= n;
    loss /= n;
    out[n] = loss === 0 ? 100 : 100 - (100 / (1 + gain / loss));
    for (let i = n + 1; i < values.length; i++) {
      const d = values[i] - values[i - 1];
      gain = (gain * (n - 1) + Math.max(0, d)) / n;
      loss = (loss * (n - 1) + Math.max(0, -d)) / n;
      out[i] = loss === 0 ? 100 : 100 - (100 / (1 + gain / loss));
    }
    return out;
  }

  function macd(values, fastN = 12) {
    const fast = Math.max(2, fastN);
    const slow = Math.max(fast + 1, Math.round((fast * 26) / 12));
    const sigN = 9;
    const fastEma = ema(values, fast);
    const slowEma = ema(values, slow);
    const macdArr = values.map((_, i) => (fastEma[i] != null && slowEma[i] != null) ? (fastEma[i] - slowEma[i]) : null);
    const validIdx = macdArr.map((v, i) => v != null ? i : -1).filter(i => i >= 0);
    const sigArr = Array(values.length).fill(null);
    if (validIdx.length >= sigN) {
      const compactSig = ema(validIdx.map(i => macdArr[i]), sigN);
      validIdx.forEach((origIdx, k) => { sigArr[origIdx] = compactSig[k]; });
    }
    const histArr = values.map((_, i) => (macdArr[i] != null && sigArr[i] != null) ? (macdArr[i] - sigArr[i]) : null);
    return { fast, slow, sigN, macd: macdArr, signal: sigArr, hist: histArr };
  }

  function atr(candles, n = 14) {
    const out = Array(candles.length).fill(null);
    if (candles.length <= n) return out;
    const tr = candles.map((c, i) => {
      const h = Number(c.high), l = Number(c.low);
      if (i === 0) return h - l;
      const pc = Number(candles[i - 1].close);
      return Math.max(h - l, Math.abs(h - pc), Math.abs(l - pc));
    });
    let sum = 0;
    for (let i = 0; i < n; i++) sum += tr[i];
    let prev = sum / n;
    out[n - 1] = prev;
    for (let i = n; i < candles.length; i++) {
      prev = (prev * (n - 1) + tr[i]) / n;
      out[i] = prev;
    }
    return out;
  }

  function adx(candles, n = 14) {
    const len = candles.length;
    const plusDi = Array(len).fill(null);
    const minusDi = Array(len).fill(null);
    const adxArr = Array(len).fill(null);
    if (len < n * 2 + 1) return { plusDi, minusDi, adx: adxArr };

    const tr = Array(len).fill(0);
    const pDm = Array(len).fill(0);
    const mDm = Array(len).fill(0);
    for (let i = 1; i < len; i++) {
      const h = Number(candles[i].high), l = Number(candles[i].low);
      const ph = Number(candles[i - 1].high), pl = Number(candles[i - 1].low), pc = Number(candles[i - 1].close);
      tr[i] = Math.max(h - l, Math.abs(h - pc), Math.abs(l - pc));
      const up = h - ph;
      const down = pl - l;
      pDm[i] = (up > down && up > 0) ? up : 0;
      mDm[i] = (down > up && down > 0) ? down : 0;
    }

    let smTr = 0, smPDm = 0, smMDm = 0;
    for (let i = 1; i <= n; i++) {
      smTr += tr[i]; smPDm += pDm[i]; smMDm += mDm[i];
    }

    const dx = Array(len).fill(null);
    for (let i = n; i < len; i++) {
      if (i > n) {
        smTr = smTr - (smTr / n) + tr[i];
        smPDm = smPDm - (smPDm / n) + pDm[i];
        smMDm = smMDm - (smMDm / n) + mDm[i];
      }
      if (smTr > 0) {
        const p = (100 * smPDm) / smTr;
        const m = (100 * smMDm) / smTr;
        plusDi[i] = p;
        minusDi[i] = m;
        dx[i] = (p + m) > 0 ? (100 * Math.abs(p - m)) / (p + m) : 0;
      }
    }

    const dxStart = n;
    const dxEnd = n * 2 - 1;
    if (dxEnd < len) {
      let sumDx = 0, cnt = 0;
      for (let i = dxStart; i <= dxEnd; i++) {
        if (dx[i] != null) { sumDx += dx[i]; cnt++; }
      }
      if (cnt > 0) {
        let prevAdx = sumDx / cnt;
        adxArr[dxEnd] = prevAdx;
        for (let i = dxEnd + 1; i < len; i++) {
          if (dx[i] != null) {
            prevAdx = ((prevAdx * (n - 1)) + dx[i]) / n;
            adxArr[i] = prevAdx;
          }
        }
      }
    }
    return { plusDi, minusDi, adx: adxArr };
  }

  function stochastic(candles, n = 14, smoothD = 3) {
    const kArr = Array(candles.length).fill(null);
    for (let i = n - 1; i < candles.length; i++) {
      let lo = Infinity, hi = -Infinity;
      for (let j = i - n + 1; j <= i; j++) {
        const hj = Number(candles[j].high), lj = Number(candles[j].low);
        if (lj < lo) lo = lj;
        if (hj > hi) hi = hj;
      }
      const c = Number(candles[i].close);
      kArr[i] = hi > lo ? ((c - lo) / (hi - lo)) * 100 : 50;
    }
    const validIdx = kArr.map((v, i) => v != null ? i : -1).filter(i => i >= 0);
    const dArr = Array(candles.length).fill(null);
    if (validIdx.length >= smoothD) {
      const compactD = sma(validIdx.map(i => kArr[i]), smoothD);
      validIdx.forEach((origIdx, k) => { dArr[origIdx] = compactD[k]; });
    }
    return { k: kArr, d: dArr };
  }

  function obv(candles) {
    const out = Array(candles.length).fill(0);
    if (!candles.length) return out;
    let running = 0;
    for (let i = 1; i < candles.length; i++) {
      const c = Number(candles[i].close), pc = Number(candles[i - 1].close);
      const vol = Number(candles[i].volume) || 0;
      if (c > pc) running += vol;
      else if (c < pc) running -= vol;
      out[i] = running;
    }
    return out;
  }

  // Pad warmup slots with whitespace { time } so oscillator logical indices stay 1:1 with candles.
  function toSeriesData(candles, values, colorFn = null) {
    return candles.map((c, i) => {
      const v = values[i];
      if (v == null || !Number.isFinite(Number(v))) return { time: c.time };
      const pt = { time: c.time, value: Number(v) };
      if (colorFn) pt.color = colorFn(Number(v));
      return pt;
    });
  }

  function addOverlayLine(candles, values, color, lineStyle = 0) {
    if (!window.investOPakChart) return;
    const series = window.investOPakChart.addLineSeries({
      color,
      lineWidth: 2,
      lineStyle,
      priceLineVisible: false,
      lastValueVisible: true
    });
    const points = candles
      .map((c, i) => (values[i] == null || !Number.isFinite(Number(values[i]))) ? null : { time: c.time, value: Number(values[i]) })
      .filter(Boolean);
    series.setData(points);
    lineSeries.push(series);
  }

  function clearOscillatorCharts() {
    if (mainSyncUnsub && window.investOPakChart) {
      try { window.investOPakChart.timeScale().unsubscribeVisibleLogicalRangeChange(mainSyncUnsub); } catch (_) {}
      mainSyncUnsub = null;
    }
    oscCharts.forEach(entry => {
      try { if (entry.ro) entry.ro.disconnect(); } catch (_) {}
      try { entry.chart.remove(); } catch (_) {}
    });
    oscCharts = [];
    const wrap = byId('adaptive-oscillators-container');
    if (wrap) wrap.innerHTML = '';
  }

  function createOscillatorPane(titleText, statHtml) {
    const wrap = byId('adaptive-oscillators-container');
    if (!wrap || !window.LightweightCharts) return null;

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const textColor = isDark ? '#94a3b8' : '#475569';
    const gridColor = isDark ? 'rgba(255,255,255,0.05)' : 'rgba(0,0,0,0.05)';
    const borderColor = isDark ? 'rgba(255,255,255,0.1)' : 'rgba(0,0,0,0.1)';

    const card = document.createElement('div');
    card.style.cssText = 'border:1px solid var(--border-color);border-radius:var(--radius-md);background:var(--bg-primary);overflow:hidden;';

    const header = document.createElement('div');
    header.style.cssText = 'display:flex;justify-content:space-between;align-items:center;padding:0.35rem 0.75rem;background:var(--bg-secondary);border-bottom:1px solid var(--border-color);font-size:0.76rem;';
    header.innerHTML = `<strong style="color:var(--text-primary);">${safe(titleText)}</strong><span style="color:var(--text-secondary);">${statHtml}</span>`;

    const plotDiv = document.createElement('div');
    plotDiv.style.cssText = 'height:130px;width:100%;';

    card.appendChild(header);
    card.appendChild(plotDiv);
    wrap.appendChild(card);

    const chart = LightweightCharts.createChart(plotDiv, {
      width: Math.max(260, plotDiv.clientWidth || wrap.clientWidth || 600),
      height: 130,
      layout: { background: { type: 'solid', color: 'transparent' }, textColor, fontSize: 10 },
      grid: { vertLines: { color: gridColor }, horzLines: { color: gridColor } },
      rightPriceScale: { borderColor, scaleMargins: { top: 0.12, bottom: 0.12 } },
      timeScale: { borderColor, fixLeftEdge: false, fixRightEdge: false, rightOffset: 5 },
      handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
      handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal }
    });

    let ro = null;
    if (window.ResizeObserver) {
      ro = new ResizeObserver(() => {
        if (plotDiv.clientWidth > 0) chart.resize(plotDiv.clientWidth, 130);
      });
      ro.observe(plotDiv);
    }

    const entry = { chart, ro, plotDiv };
    oscCharts.push(entry);
    return entry;
  }

  function wireChartSync() {
    if (!window.investOPakChart || !oscCharts.length) return;
    const mainTs = window.investOPakChart.timeScale();

    mainSyncUnsub = (range) => {
      if (syncingRange || !range) return;
      syncingRange = true;
      oscCharts.forEach(({ chart }) => {
        try { chart.timeScale().setVisibleLogicalRange(range); } catch (_) {}
      });
      syncingRange = false;
    };
    mainTs.subscribeVisibleLogicalRangeChange(mainSyncUnsub);

    oscCharts.forEach(({ chart }) => {
      chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (syncingRange || !range) return;
        syncingRange = true;
        try { mainTs.setVisibleLogicalRange(range); } catch (_) {}
        oscCharts.forEach((other) => {
          if (other.chart !== chart) {
            try { other.chart.timeScale().setVisibleLogicalRange(range); } catch (_) {}
          }
        });
        syncingRange = false;
      });
    });

    try {
      const cur = mainTs.getVisibleLogicalRange();
      if (cur) mainSyncUnsub(cur);
    } catch (_) {}
  }

  function applyIndicators() {
    lineSeries.forEach(s => { try { window.investOPakChart.removeSeries(s); } catch (_) {} });
    lineSeries = [];
    clearOscillatorCharts();

    const candles = getCandles();
    if (!candles.length) {
      const note = byId('indicator-result-note');
      if (note) note.textContent = 'Waiting for real price history from the backend.';
      return;
    }

    const closes = candles.map(c => Number(c.close));
    const prevRange = window.investOPakChart ? (() => {
      try { return window.investOPakChart.timeScale().getVisibleLogicalRange(); } catch (_) { return null; }
    })() : null;

    const result = [];
    let emaIdx = 0, smaIdx = 0;

    configured.forEach((item) => {
      const n = Math.max(2, Math.min(200, Number(item.period) || DEFAULT_PERIODS[item.id] || 14));

      if (item.id === 'ema') {
        const values = ema(closes, n);
        addOverlayLine(candles, values, EMA_COLORS[emaIdx++ % EMA_COLORS.length]);
        result.push(`EMA(${n}): ${fmt(lastFinite(values))}`);
      } else if (item.id === 'sma') {
        const values = sma(closes, n);
        addOverlayLine(candles, values, SMA_COLORS[smaIdx++ % SMA_COLORS.length]);
        result.push(`SMA(${n}): ${fmt(lastFinite(values))}`);
      } else if (item.id === 'bb') {
        const bb = bollinger(closes, n, 2);
        addOverlayLine(candles, bb.upper, 'rgba(139, 92, 246, 0.75)', 2);
        addOverlayLine(candles, bb.mid, '#8b5cf6', 0);
        addOverlayLine(candles, bb.lower, 'rgba(139, 92, 246, 0.75)', 2);
        result.push(`Bollinger(${n}, 2σ): upper ${fmt(lastFinite(bb.upper))}, middle ${fmt(lastFinite(bb.mid))}, lower ${fmt(lastFinite(bb.lower))}`);
      } else if (item.id === 'rsi') {
        const vals = rsi(closes, n);
        const last = lastFinite(vals);
        const tag = last == null ? 'Insufficient history' : (last >= 70 ? 'Overbought' : (last <= 30 ? 'Oversold' : 'Neutral'));
        result.push(`RSI(${n}): ${fmt(last)} (${tag})`);

        const pane = createOscillatorPane(`RSI (${n})`, `<strong>${fmt(last)}</strong> · ${tag}`);
        if (pane) {
          const s = pane.chart.addLineSeries({ color: '#8b5cf6', lineWidth: 2, title: `RSI ${n}` });
          s.setData(toSeriesData(candles, vals));
          s.createPriceLine({ price: 70, color: 'rgba(239,68,68,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'OB 70' });
          s.createPriceLine({ price: 30, color: 'rgba(16,185,129,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'OS 30' });
        }
      } else if (item.id === 'macd') {
        const m = macd(closes, n);
        const lastM = lastFinite(m.macd), lastS = lastFinite(m.signal), lastH = lastFinite(m.hist);
        const momTag = lastH == null ? '' : (lastH >= 0 ? 'Bullish' : 'Bearish');
        result.push(`MACD(${m.fast},${m.slow},${m.sigN}): ${fmt(lastM)} / Signal ${fmt(lastS)} / Hist ${fmt(lastH)}`);

        const pane = createOscillatorPane(
          `MACD (${m.fast}, ${m.slow}, ${m.sigN})`,
          `MACD <strong>${fmt(lastM)}</strong> · Sig <strong>${fmt(lastS)}</strong> · ${momTag}`
        );
        if (pane) {
          const histSeries = pane.chart.addHistogramSeries({ priceScaleId: 'right' });
          histSeries.setData(toSeriesData(candles, m.hist, v => v >= 0 ? 'rgba(16,185,129,0.55)' : 'rgba(239,68,68,0.55)'));
          const sigSeries = pane.chart.addLineSeries({ color: '#f59e0b', lineWidth: 1.5, title: 'Signal' });
          sigSeries.setData(toSeriesData(candles, m.signal));
          const macdSeries = pane.chart.addLineSeries({ color: '#3b82f6', lineWidth: 2, title: 'MACD' });
          macdSeries.setData(toSeriesData(candles, m.macd));
          macdSeries.createPriceLine({ price: 0, color: 'rgba(148,163,184,0.6)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
        }
      } else if (item.id === 'atr') {
        const vals = atr(candles, n);
        const last = lastFinite(vals);
        result.push(`ATR(${n}): Rs ${fmt(last)}`);

        const pane = createOscillatorPane(`ATR (${n})`, `<strong>Rs ${fmt(last)}</strong> avg daily range`);
        if (pane) {
          const s = pane.chart.addLineSeries({ color: '#ec4899', lineWidth: 2, title: `ATR ${n}` });
          s.setData(toSeriesData(candles, vals));
        }
      } else if (item.id === 'adx') {
        const a = adx(candles, n);
        const lastA = lastFinite(a.adx), lastP = lastFinite(a.plusDi), lastM = lastFinite(a.minusDi);
        const trendTag = lastA == null ? 'Insufficient history' : (lastA >= 25 ? 'Strong Trend' : 'Weak / Ranging');
        result.push(`ADX(${n}): ${fmt(lastA)} (+DI ${fmt(lastP)} / -DI ${fmt(lastM)})`);

        const pane = createOscillatorPane(
          `ADX (${n})`,
          `ADX <strong>${fmt(lastA)}</strong> (${trendTag}) · +DI ${fmt(lastP)} / -DI ${fmt(lastM)}`
        );
        if (pane) {
          const sAdx = pane.chart.addLineSeries({ color: '#f59e0b', lineWidth: 2, title: 'ADX' });
          sAdx.setData(toSeriesData(candles, a.adx));
          const sPlus = pane.chart.addLineSeries({ color: '#10b981', lineWidth: 1.5, title: '+DI' });
          sPlus.setData(toSeriesData(candles, a.plusDi));
          const sMinus = pane.chart.addLineSeries({ color: '#ef4444', lineWidth: 1.5, title: '-DI' });
          sMinus.setData(toSeriesData(candles, a.minusDi));
          sAdx.createPriceLine({ price: 25, color: 'rgba(148,163,184,0.6)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '25' });
        }
      } else if (item.id === 'stoch') {
        const st = stochastic(candles, n, 3);
        const lastK = lastFinite(st.k), lastD = lastFinite(st.d);
        const stTag = lastK == null ? '' : (lastK >= 80 ? 'Overbought' : (lastK <= 20 ? 'Oversold' : 'Neutral'));
        result.push(`Stochastic(${n},3): %K ${fmt(lastK)} / %D ${fmt(lastD)}`);

        const pane = createOscillatorPane(
          `Stochastic (${n}, 3)`,
          `%K <strong>${fmt(lastK)}</strong> · %D <strong>${fmt(lastD)}</strong> · ${stTag}`
        );
        if (pane) {
          const sK = pane.chart.addLineSeries({ color: '#06b6d4', lineWidth: 2, title: '%K' });
          sK.setData(toSeriesData(candles, st.k));
          const sD = pane.chart.addLineSeries({ color: '#f97316', lineWidth: 1.5, title: '%D' });
          sD.setData(toSeriesData(candles, st.d));
          sK.createPriceLine({ price: 80, color: 'rgba(239,68,68,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'OB 80' });
          sK.createPriceLine({ price: 20, color: 'rgba(16,185,129,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'OS 20' });
        }
      } else if (item.id === 'obv') {
        const vals = obv(candles);
        const last = lastFinite(vals);
        result.push(`OBV: ${fmtVol(last)}`);

        const pane = createOscillatorPane('OBV (On-Balance Volume)', `<strong>${fmtVol(last)}</strong>`);
        if (pane) {
          const s = pane.chart.addLineSeries({
            color: '#14b8a6',
            lineWidth: 2,
            title: 'OBV',
            priceFormat: { type: 'volume' }
          });
          s.setData(toSeriesData(candles, vals));
        }
      }
    });

    const noteEl = byId('indicator-result-note');
    if (noteEl) {
      noteEl.textContent = result.length ? `Applied to chart: ${result.join(' · ')}` : 'No indicators selected.';
    }

    if (window.investOPakChart) {
      if (window.investOPakVisibleStartTime && window.investOPakVisibleEndTime) {
        try { window.investOPakChart.timeScale().setVisibleRange({ from: window.investOPakVisibleStartTime, to: window.investOPakVisibleEndTime }); } catch (_) {}
      } else if (prevRange) {
        try { window.investOPakChart.timeScale().setVisibleLogicalRange(prevRange); } catch (_) {}
      } else {
        window.investOPakChart.timeScale().fitContent();
      }
    }

    wireChartSync();
  }

  window.investOPakReapplyIndicators = applyIndicators;

  function renderConfigs() {
    const listEl = byId('indicator-config-list');
    if (!listEl) return;

    listEl.innerHTML = configured.map((item, i) => `
      <div style="display:flex;align-items:center;gap:.65rem;flex-wrap:wrap;border:1px solid var(--border-color);border-radius:var(--radius-md);padding:.65rem .75rem;">
        <strong style="min-width:125px;">${safe(INDICATOR_LABELS[item.id] || item.id.toUpperCase())}${OVERLAY_IDS.has(item.id) ? ' <small style="font-weight:500;color:var(--text-muted);">(Overlay)</small>' : ' <small style="font-weight:500;color:var(--text-muted);">(Panel)</small>'}</strong>
        ${item.id === 'obv'
          ? '<span style="font-size:.8rem;color:var(--text-muted);">Cumulative volume flow</span>'
          : `<label style="font-size:.82rem;color:var(--text-secondary);">Period
              <input type="number" min="2" max="200" value="${item.period}" data-period-index="${i}" class="form-control" style="width:88px;display:inline-block;margin-left:.3rem;">
            </label>`
        }
        <button type="button" class="tab-btn" data-remove-index="${i}" aria-label="Remove ${safe(item.id)}">Remove</button>
      </div>`).join('') || '<div style="color:var(--text-secondary);font-size:.85rem;">No indicators selected. Add one above to begin.</div>';

    listEl.querySelectorAll('[data-period-index]').forEach(el => {
      el.addEventListener('change', e => {
        configured[Number(e.target.dataset.periodIndex)].period = Math.max(2, Math.min(200, Number(e.target.value) || 14));
        applyIndicators();
      });
    });

    listEl.querySelectorAll('[data-remove-index]').forEach(el => {
      el.addEventListener('click', e => {
        configured.splice(Number(e.currentTarget.dataset.removeIndex), 1);
        renderConfigs();
        applyIndicators();
      });
    });

    applyIndicators();
  }

  // Past out-of-sample accuracy of the current signal for this stock (yearly walk-forward test).
  async function renderTrackRecord(ticker, code) {
    const el = byId('regime-track-record');
    if (!el) return;
    try {
      const r = await fetch(`/api/track-record/${encodeURIComponent(ticker)}`);
      if (!r.ok) { el.textContent = ''; return; }
      const t = await r.json();
      if (!t.available) {
        el.innerHTML = '<span style="color:var(--text-muted);">Past accuracy: this stock has not been tested yet (it needs at least two years of price history).</span>';
        return;
      }
      const s = t.signals?.[code];
      const label = { good: 'Reliable', fair: 'Partly reliable', weak: 'Weak', none: 'Not reliable', not_enough_data: 'Not enough data' }[t.verdict?.level] || '';
      const overallLine = `Overall HMM walk-forward accuracy for ${safe(ticker)} (${t.tested_from}–${t.tested_to}, ${Number(t.days_checked || 0).toLocaleString()} days): <strong>${fmt(t.right_pct, 1)}%</strong>`
        + (t.simple_rule_right_pct != null ? ` (vs ${fmt(t.simple_rule_right_pct, 1)}% simple trend rule).` : '.');
      const regimeLine = s
        ? ` When calling “${safe(s.name)}”, it was right <strong>${fmt(s.right_when_said_pct, 1)}%</strong> of the time`
          + (s.share_actual_pct != null ? ` (base frequency ${fmt(s.share_actual_pct, 1)}%).` : '.')
        : '';
      el.innerHTML = `<div style="background:var(--bg-secondary);padding:.55rem .7rem;border-radius:var(--radius-sm);border:1px solid var(--border-color);">
          <div style="font-size:0.70rem;color:var(--text-muted);font-weight:700;text-transform:uppercase;margin-bottom:2px;">Walk-Forward HMM Accuracy · ${safe(label)}</div>
          ${overallLine}${regimeLine} <a href="track-record.html?ticker=${encodeURIComponent(ticker)}">Year by year →</a></div>`;
    } catch (_) {
      el.textContent = '';
    }
  }

  async function loadPanel() {
    const rawTicker = new URLSearchParams(location.search).get('ticker') || 'LUCK';
    const ticker = rawTicker.replace(/(NC|XD|XR|XB|SPOT)$/, '').trim().toUpperCase();
    byId('adaptive-api-status').textContent = 'Loading stock analysis…';
    try {
      let a = window.investOPakAnalysis;
      if (!a) {
        let r = await fetch(`/api/stocks/${encodeURIComponent(ticker)}/analysis?days=1`);
        if (!r.ok && ticker.endsWith('H')) {
          r = await fetch(`/api/stocks/${encodeURIComponent(ticker.replace(/H$/, ''))}/analysis?days=1`);
        }
        if (!r.ok) throw new Error((await r.json()).detail || `Analysis API ${r.status}`);
        a = await r.json();
        window.investOPakAnalysis = a;
      }
      const reg = a.regime || {};
      const cal = a.calibration || null;
      byId('hmm-regime-value').textContent = reg.label || reg.code || 'Unavailable';
      byId('hmm-regime-meta').textContent = `Updated ${a.as_of || '—'} · Regime: ${reg.label || reg.code || '—'}`;

      const rawEl = byId('raw-regime-conf');
      if (rawEl) rawEl.textContent = (reg.confidence != null) ? `${reg.confidence}%` : 'Unavailable';

      const calEl = byId('calibrated-outcome-prob');
      if (calEl) {
        if (cal && cal.calibrated_outcome_prob_pct != null) {
          calEl.textContent = `${Number(cal.calibrated_outcome_prob_pct).toFixed(1)}%`;
        } else {
          calEl.textContent = 'Unavailable';
        }
      }

      renderTrackRecord(ticker, reg.code);
      byId('hmm-probabilities').innerHTML = Object.entries(reg.probabilities || {}).map(([k, v]) => `<div>${safe(({ bullish: 'Upward-trend signals', bearish: 'Downward-trend signals', sideways: 'Sideways-market signals' }[String(k).toLowerCase()] || String(k).replace(/_/g, ' ')))} <strong>${safe(v)}%</strong></div>`).join('') || 'A detailed breakdown is not available for this stock.';
      byId('adaptive-api-status').textContent = 'Analysis ready';
      const g = await fetch(`/api/engine/ga/${encodeURIComponent(ticker)}`);
      if (g.ok) {
        const ga = await g.json(), genome = ga.best_genome || ga.results?.ga?.genome || {};
        const labels = { use_rsi: 'RSI', use_macd: 'MACD', use_ema: 'EMA', use_bb: 'Bollinger Bands', use_adx: 'ADX', use_obv: 'OBV', use_atr: 'ATR', use_stoch: 'Stochastic' };
        const selected = Object.entries(labels).filter(([k]) => Number(genome[k]) === 1).map(([, v]) => v);
        byId('ga-summary').innerHTML = `<div><strong>Indicators used:</strong> ${safe(selected.join(', ') || 'Not recorded')}</div>
          <div><strong>Settings:</strong> RSI ${safe(genome.rsi_period ?? '—')} · EMA ${safe(genome.ema_fast ?? '—')}/${safe(genome.ema_slow ?? '—')} · MACD ${safe(genome.macd_fast ?? '—')}/${safe(genome.macd_slow ?? '—')}/${safe(genome.macd_signal ?? '—')}</div>
          <div><strong>Historical test return:</strong> ${fmt((ga.results?.ga?.test?.total_return ?? NaN) * 100)}% · <strong>Risk-adjusted score:</strong> ${fmt(ga.results?.ga?.test?.sharpe)}</div>
          <div><strong>Largest historical decline:</strong> ${fmt((ga.results?.ga?.test?.max_drawdown ?? NaN) * 100)}%</div>`;
        byId('ga-verdict').textContent = ga.verdict || 'These are historical test results, not a promise of future performance.';
      } else {
        byId('ga-summary').textContent = 'Standard indicator settings are being used for this stock.';
        byId('ga-verdict').textContent = 'Stock-specific tuning is not available yet; no optimized result is being implied.';
      }
      if (window.investOPakChart && window.investOPakCandles && getCandles().length) {
        applyIndicators();
      }
    } catch (_) {
      byId('adaptive-api-status').textContent = 'Analysis unavailable';
      byId('hmm-regime-value').textContent = 'Unavailable';
      byId('hmm-regime-meta').textContent = 'Could not load market conditions. Please try again shortly.';
      const rawEl = byId('raw-regime-conf'); if (rawEl) rawEl.textContent = 'Unavailable';
      const calEl = byId('calibrated-outcome-prob'); if (calEl) calEl.textContent = 'Unavailable';
      byId('ga-summary').textContent = 'Custom indicator settings are temporarily unavailable. You can still explore the available price analysis.';
    }
  }

  function initIndicatorPanel() {
    renderConfigs();
    if (!window.investOPakCandles || !getCandles().length) {
      let tries = 0;
      const wait = setInterval(() => {
        tries++;
        if (window.investOPakChart && window.investOPakCandles && getCandles().length) {
          clearInterval(wait);
          applyIndicators();
        } else if (tries > 80) {
          clearInterval(wait);
        }
      }, 100);
    }
  }

  byId('add-indicator-btn').addEventListener('click', () => {
    const id = byId('indicator-to-add').value;
    configured.push({ id, period: DEFAULT_PERIODS[id] || 14 });
    renderConfigs();
  });

  byId('reset-indicators-btn').addEventListener('click', () => {
    configured = defaults();
    renderConfigs();
  });

  if (window.MutationObserver) {
    const themeObs = new MutationObserver(() => {
      if (oscCharts.length && getCandles().length) applyIndicators();
    });
    themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }

  window.addEventListener('load', () => {
    initIndicatorPanel();
    loadPanel();
  });
})();
