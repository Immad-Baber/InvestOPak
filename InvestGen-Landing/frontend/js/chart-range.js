/*!
 * InvestOPak ChartRange - one shared time-range filter for every Lightweight Charts chart.
 *
 *   const range = ChartRange.attach({
 *     chart,                           // Lightweight Charts instance
 *     getCandles: () => candles,       // [{time:'YYYY-MM-DD', ...}] sorted ascending (the FULL history)
 *     mount: document.getElementById('chart-filters-container'),  // its contents are replaced by the filter bar
 *     linked: [otherChart],            // optional: charts that should show the same window
 *     onChange: (info) => {}           // optional: {key, from, to, fromIdx, toIdx, sessions}
 *   });
 *   range.refresh();                   // call after the candle data changes (new ticker / data loaded)
 *
 * Speed: the data is loaded ONCE. Choosing a range only moves the visible window with
 * setVisibleLogicalRange(), found by binary search, so it is instant even for 6,000+ candles and
 * never triggers a network request or a series.setData().
 */
(function (global) {
  'use strict';

  var PRESETS = [
    ['1M', 'month', 1], ['3M', 'month', 3], ['6M', 'month', 6],
    ['YTD', 'ytd', 0], ['1Y', 'year', 1], ['5Y', 'year', 5], ['10Y', 'year', 10], ['ALL', 'all', 0]
  ];

  function injectStyles() {
    if (document.getElementById('chart-range-styles')) return;
    var css = [
      '.cr-bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;font-size:.78rem}',
      '.cr-presets{display:inline-flex;gap:2px;flex-wrap:wrap}',
      '.cr-btn{border:1px solid var(--border-color,#e2e8f0);background:var(--bg-secondary,#fff);color:var(--text-secondary,#475569);',
      'padding:3px 9px;border-radius:6px;font:inherit;font-weight:600;cursor:pointer;line-height:1.4}',
      '.cr-btn:hover{background:var(--bg-hover,#f1f5f9)}',
      '.cr-btn.active{background:var(--accent-color,#1d4ed8);border-color:var(--accent-color,#1d4ed8);color:#fff}',
      '.cr-years{display:inline-flex;align-items:center;gap:4px;color:var(--text-muted,#94a3b8);font-weight:600}',
      '.cr-years select{border:1px solid var(--border-color,#e2e8f0);background:var(--bg-secondary,#fff);color:var(--text-primary,#0f172a);',
      'border-radius:6px;padding:3px 4px;font:inherit;cursor:pointer;max-width:92px}',
      '.cr-years select.active{border-color:var(--accent-color,#1d4ed8);box-shadow:0 0 0 1px var(--accent-color,#1d4ed8)}',
      '.cr-info{color:var(--text-muted,#94a3b8);font-variant-numeric:tabular-nums;white-space:nowrap}'
    ].join('');
    var el = document.createElement('style');
    el.id = 'chart-range-styles';
    el.textContent = css;
    document.head.appendChild(el);
  }

  // first index whose time >= t (times are 'YYYY-MM-DD' strings, so string comparison is date comparison)
  function lowerBound(candles, t) {
    var lo = 0, hi = candles.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (String(candles[mid].time) < t) lo = mid + 1; else hi = mid; }
    return lo;
  }
  // last index whose time <= t
  function upperBound(candles, t) {
    var lo = 0, hi = candles.length;
    while (lo < hi) { var mid = (lo + hi) >> 1; if (String(candles[mid].time) <= t) lo = mid + 1; else hi = mid; }
    return lo - 1;
  }
  function pad(n) { return n < 10 ? '0' + n : '' + n; }
  function iso(d) { return d.getUTCFullYear() + '-' + pad(d.getUTCMonth() + 1) + '-' + pad(d.getUTCDate()); }
  function yearOf(t) { return parseInt(String(t).slice(0, 4), 10); }

  function attach(opts) {
    injectStyles();
    var chart = opts.chart, mount = opts.mount, linked = opts.linked || [];
    var getCandles = opts.getCandles || function () { return []; };
    var state = { key: 'ALL', fromYear: null, toYear: null };
    var els = {};

    function build() {
      if (!mount) return;
      mount.innerHTML = '';
      var bar = document.createElement('div');
      bar.className = 'cr-bar';
      var presets = document.createElement('div');
      presets.className = 'cr-presets';
      PRESETS.forEach(function (p) {
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'cr-btn' + (p[0] === 'ALL' ? ' active' : '');
        b.textContent = p[0] === 'ALL' ? 'All' : p[0];
        b.dataset.period = p[0];
        b.addEventListener('click', function () { applyPreset(p[0]); });
        presets.appendChild(b);
      });
      var years = document.createElement('span');
      years.className = 'cr-years';
      years.title = 'Show only the years you pick, e.g. 2000 to 2005';
      years.innerHTML = '<span>Years</span>';
      els.from = document.createElement('select');
      els.to = document.createElement('select');
      els.from.setAttribute('aria-label', 'From year');
      els.to.setAttribute('aria-label', 'To year');
      var dash = document.createElement('span'); dash.textContent = '–';
      years.appendChild(els.from); years.appendChild(dash); years.appendChild(els.to);
      els.from.addEventListener('change', onYearChange);
      els.to.addEventListener('change', onYearChange);
      els.info = document.createElement('span');
      els.info.className = 'cr-info';
      bar.appendChild(presets); bar.appendChild(years); bar.appendChild(els.info);
      mount.appendChild(bar);
      els.presets = presets;
    }

    function fillYearSelects() {
      if (!els.from) return;
      var c = getCandles();
      if (!c.length) { els.from.innerHTML = els.to.innerHTML = ''; return; }
      var y0 = yearOf(c[0].time), y1 = yearOf(c[c.length - 1].time), html = '';
      for (var y = y0; y <= y1; y++) html += '<option value="' + y + '">' + y + '</option>';
      els.from.innerHTML = html; els.to.innerHTML = html;
      els.from.value = y0; els.to.value = y1;
    }

    function setActive(key) {
      state.key = key;
      if (els.presets) Array.prototype.forEach.call(els.presets.children, function (b) {
        b.classList.toggle('active', b.dataset.period === key);
      });
      if (els.from) { var custom = key === 'YEARS'; els.from.classList.toggle('active', custom); els.to.classList.toggle('active', custom); }
    }

    function show(i0, i1, key) {
      var c = getCandles();
      if (!c.length || i1 < i0) { if (els.info) els.info.textContent = 'No data for this range'; return; }
      var extra = (i1 === c.length - 1) ? (global.__liveCandleExtra || 0) : 0;      // room for the live candle
      var logical = { from: i0 - 0.5, to: i1 + 0.5 + extra };
      try { chart.timeScale().setVisibleLogicalRange(logical); } catch (e) {}
      linked.forEach(function (ch) { try { ch.timeScale().setVisibleLogicalRange(logical); } catch (e) {} });
      var from = c[i0].time, to = c[i1].time, all = (i0 === 0 && i1 === c.length - 1);
      if (els.info) els.info.textContent = String(from).slice(0, 10) + ' → ' + String(to).slice(0, 10) + ' · ' + (i1 - i0 + 1).toLocaleString() + ' sessions';
      // Back-compat with adaptive-analysis.js, which restores the zoom after it redraws indicator lines.
      global.investOPakVisibleStartTime = all ? null : from;
      global.investOPakVisibleEndTime = all ? null : to;
      if (opts.onChange) opts.onChange({ key: key, from: from, to: to, fromIdx: i0, toIdx: i1, sessions: i1 - i0 + 1 });
    }

    function applyPreset(key) {
      var c = getCandles();
      setActive(key);
      if (!c.length) return;
      if (els.from) { els.from.value = yearOf(c[0].time); els.to.value = yearOf(c[c.length - 1].time); }
      var last = c.length - 1, i0 = 0, def = PRESETS.filter(function (p) { return p[0] === key; })[0];
      if (def && def[1] !== 'all') {
        var end = new Date(String(c[last].time).slice(0, 10) + 'T00:00:00Z'), start;
        if (def[1] === 'month') { start = new Date(end); start.setUTCMonth(start.getUTCMonth() - def[2]); }
        else if (def[1] === 'year') { start = new Date(end); start.setUTCFullYear(start.getUTCFullYear() - def[2]); }
        else { start = new Date(Date.UTC(end.getUTCFullYear(), 0, 1)); }
        i0 = lowerBound(c, iso(start));
      }
      if (key === 'ALL') {
        try { chart.timeScale().fitContent(); } catch (e) {}
        linked.forEach(function (ch) { try { ch.timeScale().fitContent(); } catch (e) {} });
      }
      show(Math.min(i0, last), last, key);
      if (key === 'ALL') { global.investOPakVisibleStartTime = null; global.investOPakVisibleEndTime = null; }
    }

    function applyYears(fromYear, toYear) {
      var c = getCandles();
      if (!c.length) return;
      if (fromYear > toYear) { var t = fromYear; fromYear = toYear; toYear = t; }
      state.fromYear = fromYear; state.toYear = toYear;
      if (els.from) { els.from.value = fromYear; els.to.value = toYear; }
      setActive('YEARS');
      show(lowerBound(c, fromYear + '-01-01'), upperBound(c, toYear + '-12-31'), 'YEARS');
    }

    function onYearChange() { applyYears(parseInt(els.from.value, 10), parseInt(els.to.value, 10)); }

    build();
    fillYearSelects();

    return {
      applyPreset: applyPreset,
      applyYears: applyYears,
      // Call when the candle array was replaced: rebuilds the year list and re-applies the current choice.
      refresh: function () {
        fillYearSelects();
        if (state.key === 'YEARS' && state.fromYear != null) applyYears(state.fromYear, state.toYear);
        else applyPreset(state.key || 'ALL');
      },
      current: function () { return { key: state.key, fromYear: state.fromYear, toYear: state.toYear }; }
    };
  }

  global.ChartRange = { attach: attach };
})(window);
