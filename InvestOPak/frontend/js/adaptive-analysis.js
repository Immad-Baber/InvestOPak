(function () {
  const byId = id => document.getElementById(id);
  const params = { ema: 20, sma: 50, rsi: 14, macd: 12, bb: 20, atr: 14, adx: 14, stoch: 14 };
  const defaults = () => [{id:'ema', period:20},{id:'sma',period:50}];
  let configured = defaults(), lineSeries = [];
  const fmt = (n, digits=2) => Number.isFinite(Number(n)) ? Number(n).toFixed(digits) : '—';
  const safe = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  // Full price history comes from the fast /candles endpoint; the analysis payload now only carries the latest bar.
  const getCandles = () => window.investOPakCandleData || window.investOPakAnalysis?.candles || [];
  const getCloses = () => getCandles().map(c => Number(c.close));
  function sma(values, n) { return values.map((_,i) => i+1<n ? null : values.slice(i-n+1,i+1).reduce((a,b)=>a+b,0)/n); }
  function ema(values,n) {
    const out=Array(values.length).fill(null); if(values.length<n)return out;
    let prev=values.slice(0,n).reduce((a,b)=>a+b,0)/n; out[n-1]=prev; const k=2/(n+1);
    for(let i=n;i<values.length;i++){prev=values[i]*k+prev*(1-k);out[i]=prev;} return out;
  }
  function rsi(values,n) {
    const out=Array(values.length).fill(null); if(values.length<=n)return out;
    let gain=0,loss=0;
    for(let i=1;i<=n;i++){const d=values[i]-values[i-1];gain+=Math.max(0,d);loss+=Math.max(0,-d);}
    gain/=n;loss/=n;out[n]=loss===0?100:100-(100/(1+gain/loss));
    for(let i=n+1;i<values.length;i++){const d=values[i]-values[i-1];gain=(gain*(n-1)+Math.max(0,d))/n;loss=(loss*(n-1)+Math.max(0,-d))/n;out[i]=loss===0?100:100-(100/(1+gain/loss));}
    return out;
  }
  function addLineData(id, period, key, values) {
    if(!window.investOPakChart) return;
    const candles=getCandles();
    const series=window.investOPakChart.addLineSeries({color: key==='ema'?'#2563eb':key==='sma'?'#10b981':key==='bb'?'#8b5cf6':'#f59e0b',lineWidth:2,priceLineVisible:false,lastValueVisible:true});
    const points = values.map((v,i)=>v==null||!Number.isFinite(v)?null:{time:candles[i]?.time,value:v}).filter(Boolean);
    series.setData(points);      // full history: the year-range filter only moves the visible window
    lineSeries.push(series);
  }
  function applyIndicators() {
    lineSeries.forEach(s=>{try{window.investOPakChart.removeSeries(s);}catch{}});
    lineSeries=[];
    const closes=getCloses();
    if(!closes.length){byId('indicator-result-note').textContent='Waiting for real price history from the backend.';return;}
    const result=[];
    configured.forEach((item,index)=>{
      const n=Math.max(2,Math.min(200,Number(item.period)||14));
      if(item.id==='ema'||item.id==='sma'){
        const values=item.id==='ema'?ema(closes,n):sma(closes,n);
        addLineData(item.id,n,item.id,values);
        result.push(`${item.id.toUpperCase()}(${n}): ${fmt(values.at(-1))}`);
      } else if(item.id==='bb'){
        const mid=sma(closes,n);
        const upper=mid.map((m,i)=>m==null?null:m+2*Math.sqrt(closes.slice(i-n+1,i+1).reduce((s,v)=>s+(v-m)**2,0)/n));
        const lower=mid.map((m,i)=>m==null?null:m-(2*Math.sqrt(closes.slice(i-n+1,i+1).reduce((s,v)=>s+(v-m)**2,0)/n)));
        addLineData('bb',n,'bb',upper); addLineData('bb',n,'bb',mid); addLineData('bb',n,'bb',lower);
        result.push(`Bollinger(${n}, 2σ): upper ${fmt(upper.at(-1))}, middle ${fmt(mid.at(-1))}, lower ${fmt(lower.at(-1))}`);
      } else if(item.id==='rsi') {
        result.push(`RSI(${n}): ${fmt(rsi(closes,n).at(-1))}`);
      } else {
        const apiKey={macd:'macd',atr:'atr',adx:'adx',stoch:'stoch'}[item.id];
        const ind=window.investOPakAnalysis?.indicators?.[apiKey];
        const vals=ind?.lines ? Object.values(ind.lines).map(a=>a.at(-1)) : [];
        result.push(`${item.id.toUpperCase()}(${n}): ${vals.length?vals.map(v=>fmt(v)).join(' / '):'parameter saved; refresh analysis to recalculate this indicator'}`);
      }
    });
    byId('indicator-result-note').textContent=result.length ? `Applied to chart: ${result.join(' · ')}` : 'No indicators selected.';
    if(window.investOPakChart) {
      window.investOPakChart.timeScale().fitContent();
      if(window.investOPakVisibleStartTime && window.investOPakVisibleEndTime) {
        try { window.investOPakChart.timeScale().setVisibleRange({ from: window.investOPakVisibleStartTime, to: window.investOPakVisibleEndTime }); } catch(e) {}
      }
    }
  }
  window.investOPakReapplyIndicators = applyIndicators;
  function renderConfigs() {
    byId('indicator-config-list').innerHTML=configured.map((item,i)=>`
      <div style="display:flex;align-items:center;gap:.65rem;flex-wrap:wrap;border:1px solid var(--border-color);border-radius:var(--radius-md);padding:.65rem .75rem;">
        <strong style="min-width:110px;">${safe(({ema:'EMA',sma:'SMA',rsi:'RSI',macd:'MACD',bb:'Bollinger Bands',atr:'ATR',adx:'ADX',stoch:'Stochastic'})[item.id])}</strong>
        <label style="font-size:.82rem;color:var(--text-secondary);">Period
          <input type="number" min="2" max="200" value="${item.period}" data-period-index="${i}" class="form-control" style="width:88px;display:inline-block;margin-left:.3rem;">
        </label>
        <button type="button" class="tab-btn" data-remove-index="${i}" aria-label="Remove ${item.id}">Remove</button>
      </div>`).join('') || '<div style="color:var(--text-secondary);font-size:.85rem;">No indicators selected. Add one above to begin.</div>';
    byId('indicator-config-list').querySelectorAll('[data-period-index]').forEach(el=>el.addEventListener('change',e=>{
      configured[Number(e.target.dataset.periodIndex)].period=Math.max(2,Math.min(200,Number(e.target.value)||14));applyIndicators();
    }));
    byId('indicator-config-list').querySelectorAll('[data-remove-index]').forEach(el=>el.addEventListener('click',e=>{
      configured.splice(Number(e.currentTarget.dataset.removeIndex),1);renderConfigs();applyIndicators();
    }));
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
      const label = {good:'Reliable', fair:'Partly reliable', weak:'Weak', none:'Not reliable', not_enough_data:'Not enough data'}[t.verdict?.level] || '';
      const overallLine = `Overall HMM walk-forward accuracy for ${safe(ticker)} (${t.tested_from}–${t.tested_to}, ${Number(t.days_checked || 0).toLocaleString()} days): <strong>${fmt(t.right_pct,1)}%</strong>`
        + (t.simple_rule_right_pct != null ? ` (vs ${fmt(t.simple_rule_right_pct,1)}% simple trend rule).` : '.');
      const regimeLine = s
        ? ` When calling “${safe(s.name)}”, it was right <strong>${fmt(s.right_when_said_pct,1)}%</strong> of the time`
          + (s.share_actual_pct != null ? ` (base frequency ${fmt(s.share_actual_pct,1)}%).` : '.')
        : '';
      el.innerHTML = `<div style="background:var(--bg-secondary);padding:.55rem .7rem;border-radius:var(--radius-sm);border:1px solid var(--border-color);">
          <div style="font-size:0.70rem;color:var(--text-muted);font-weight:700;text-transform:uppercase;margin-bottom:2px;">Walk-Forward HMM Accuracy · ${safe(label)}</div>
          ${overallLine}${regimeLine} <a href="track-record.html?ticker=${encodeURIComponent(ticker)}">Year by year →</a></div>`;
    } catch (e) { el.textContent = ''; }
  }
  async function loadPanel() {
    const rawTicker=new URLSearchParams(location.search).get('ticker') || 'LUCK';
    const ticker=rawTicker.replace(/(NC|XD|XR|XB|SPOT)$/, '').trim().toUpperCase();
    byId('adaptive-api-status').textContent='Loading stock analysis…';
    try {
      let a = window.investOPakAnalysis;
      if (!a) {
        let r = await fetch(`/api/stocks/${encodeURIComponent(ticker)}/analysis?days=1`);
        if (!r.ok && ticker.endsWith('H')) {
          r = await fetch(`/api/stocks/${encodeURIComponent(ticker.replace(/H$/, ''))}/analysis?days=1`);
        }
        if(!r.ok) throw new Error((await r.json()).detail || `Analysis API ${r.status}`);
        a=await r.json(); window.investOPakAnalysis=a;
      }
      const reg=a.regime||{};
      const cal=a.calibration||null;
      byId('hmm-regime-value').textContent=reg.label||reg.code||'Unavailable';
      byId('hmm-regime-meta').textContent=`Updated ${a.as_of||'—'} · Regime: ${reg.label||reg.code||'—'}`;

      const rawEl=byId('raw-regime-conf');
      if(rawEl) rawEl.textContent = (reg.confidence!=null) ? `${reg.confidence}%` : 'Unavailable';

      const calEl=byId('calibrated-outcome-prob');
      if(calEl) {
        if(cal && cal.calibrated_outcome_prob_pct != null) {
          calEl.textContent = `${Number(cal.calibrated_outcome_prob_pct).toFixed(1)}%`;
        } else {
          calEl.textContent = 'Unavailable';
        }
      }

      renderTrackRecord(ticker, reg.code);
      byId('hmm-probabilities').innerHTML=Object.entries(reg.probabilities||{}).map(([k,v])=>`<div>${safe(({bullish:'Upward-trend signals',bearish:'Downward-trend signals',sideways:'Sideways-market signals'}[String(k).toLowerCase()]||String(k).replace(/_/g,' ')))} <strong>${safe(v)}%</strong></div>`).join('')||'A detailed breakdown is not available for this stock.';
      byId('adaptive-api-status').textContent='Analysis ready';
      const g=await fetch(`/api/engine/ga/${encodeURIComponent(ticker)}`);
      if(g.ok){
        const ga=await g.json(), genome=ga.best_genome||ga.results?.ga?.genome||{};
        const labels={use_rsi:'RSI',use_macd:'MACD',use_ema:'EMA',use_bb:'Bollinger Bands',use_adx:'ADX',use_obv:'OBV',use_atr:'ATR',use_stoch:'Stochastic'};
        const selected=Object.entries(labels).filter(([k])=>Number(genome[k])===1).map(([k,v])=>v);
        byId('ga-summary').innerHTML=`<div><strong>Indicators used:</strong> ${safe(selected.join(', ')||'Not recorded')}</div>
          <div><strong>Settings:</strong> RSI ${safe(genome.rsi_period??'—')} · EMA ${safe(genome.ema_fast??'—')}/${safe(genome.ema_slow??'—')} · MACD ${safe(genome.macd_fast??'—')}/${safe(genome.macd_slow??'—')}/${safe(genome.macd_signal??'—')}</div>
          <div><strong>Historical test return:</strong> ${fmt((ga.results?.ga?.test?.total_return??NaN)*100)}% · <strong>Risk-adjusted score:</strong> ${fmt(ga.results?.ga?.test?.sharpe)}</div>
          <div><strong>Largest historical decline:</strong> ${fmt((ga.results?.ga?.test?.max_drawdown??NaN)*100)}%</div>`;
        byId('ga-verdict').textContent=ga.verdict||'These are historical test results, not a promise of future performance.';
      } else {
        byId('ga-summary').textContent='Standard indicator settings are being used for this stock.';
        byId('ga-verdict').textContent='Stock-specific tuning is not available yet; no optimized result is being implied.';
      }
      if(!window.investOPakCandles) {
        // Chart initialization is asynchronous; let it finish before attaching overlays.
        let tries=0; const wait=setInterval(()=>{tries++;if(window.investOPakChart&&window.investOPakCandles){clearInterval(wait);renderConfigs();}else if(tries>50)clearInterval(wait);},100);
      } else renderConfigs();
    } catch(e) {
      byId('adaptive-api-status').textContent='Analysis unavailable';
      byId('hmm-regime-value').textContent='Unavailable';
      byId('hmm-regime-meta').textContent='Could not load market conditions. Please try again shortly.';
      const rawEl=byId('raw-regime-conf'); if(rawEl) rawEl.textContent='Unavailable';
      const calEl=byId('calibrated-outcome-prob'); if(calEl) calEl.textContent='Unavailable';
      byId('ga-summary').textContent='Custom indicator settings are temporarily unavailable. You can still explore the available price analysis.';
    }
  }
  byId('add-indicator-btn').addEventListener('click',()=>{
    const id=byId('indicator-to-add').value;
    configured.push({id,period:params[id]||14});renderConfigs();
  });
  byId('reset-indicators-btn').addEventListener('click',()=>{configured=defaults();renderConfigs();});
  window.addEventListener('load',loadPanel);
})();