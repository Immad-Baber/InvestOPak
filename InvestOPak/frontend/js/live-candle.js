/*!
 * InvestOPak LiveCandle - draws the newest session as a candle on a Lightweight Charts candlestick series.
 *
 *   const live = LiveCandle.start({ series, symbol: () => 'KSE100', getLastCandle: () => candles.at(-1) });
 *   live.tick();   // optional: refresh now (e.g. after the series data was replaced)
 *
 * It only DRAWS the candle (series.update). Nothing is written to the CSV price files, the models or the
 * calibration records. A candle is shown only when the quote's session date is newer than the last
 * historical candle, so history is never overwritten. Stocks whose provider gives no open use the previous
 * close as the open (marked in the tooltip of the price line).
 */
(function (global) {
  'use strict';
  var BASE = (location.protocol === 'file:' || (location.port && location.port !== '8000')) ? 'http://localhost:8000' : '';

  function pktSessionDate() {
    var d = new Date(Date.now() + 5 * 3600 * 1000);
    var day = d.getUTCDay();
    if (day === 6) d.setUTCDate(d.getUTCDate() - 1); // Saturday -> Friday
    else if (day === 0) d.setUTCDate(d.getUTCDate() - 2); // Sunday -> Friday
    return d.toISOString().slice(0, 10);
  }
  function num(x) { x = Number(x); return isFinite(x) && x > 0 ? x : null; }

  function start(opts) {
    var timer = null, stopped = false, busy = false;
    async function tick() {
      if (stopped || busy) return;
      var sym = opts.symbol && opts.symbol(), last = opts.getLastCandle && opts.getLastCandle();
      if (!sym || !last) return;
      busy = true;
      try {
        var r = await fetch(BASE + '/api/market/quote/' + encodeURIComponent(sym), { cache: 'no-store' });
        if (!r.ok) return;
        var q = await r.json(), price = num(q.last);
        var day = q.as_of_date || (q.is_live && q.market_open ? pktSessionDate() : null);
        if (!price || !day) return;
        
        var dayStr = String(day).slice(0, 10);
        var dObj = new Date(dayStr + 'T12:00:00Z');
        var dow = dObj.getUTCDay();
        if (dow === 0 || dow === 6) return; // Strict block: Never synthesize weekend bars (Sat/Sun)
        if (!q.market_open && dayStr <= String(last.time).slice(0, 10)) return; // Market closed: history is static
        if (dayStr <= String(last.time).slice(0, 10)) return;   // Nothing newer than history

        var ch = Number(q.change || 0);
        var open = num(q.open);
        if (!open) {
          open = (ch !== 0) ? (price - ch) : (num(last.close) || price);
        }
        var candle = {
          time: dayStr, open: open, close: price,
          high: Math.max(num(q.high) || price, price, open), low: Math.min(num(q.low) || price, price, open)
        };
        opts.series.update(candle);
        global.__liveCandleExtra = 1;            // lets ChartRange keep this bar inside the visible window
        if (opts.onUpdate) opts.onUpdate(candle, q);
      } catch (e) { /* offline / backend restarting: keep the chart as it is */ }
      finally { busy = false; }
    }
    tick();
    timer = setInterval(tick, opts.intervalMs || 15000);
    return { tick: tick, stop: function () { stopped = true; clearInterval(timer); } };
  }
  global.LiveCandle = { start: start };
})(window);
