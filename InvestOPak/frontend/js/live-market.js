/* InvestOPak live quote adapter.
 * Only values returned by the configured backend provider are labelled live.
 * Historical candles and HMM/regime outputs remain separate.
 */
(() => {
  'use strict';
  const BASE = (location.protocol === 'file:' || (location.port && location.port !== '8000')) ? 'http://localhost:8000' : '';
  const API = `${BASE}/api/market`;
  const fmt = n => Number(n).toLocaleString('en-PK', {minimumFractionDigits:2, maximumFractionDigits:2});
  const pct = n => `${Number(n) > 0 ? '+' : ''}${Number(n).toFixed(2)}%`;
  const getJSON = async url => {
    const r = await fetch(url, {cache:'no-store'});
    const payload = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(payload.detail || `API ${r.status}`);
    return payload;
  };
  function ensureStatus() {
    let el = document.getElementById('investopak-live-status');
    if (!el) {
      el = document.createElement('div'); el.id = 'investopak-live-status';
      el.setAttribute('role','status'); el.setAttribute('aria-live','polite');
      el.style.cssText = 'position:fixed;right:12px;bottom:12px;z-index:9999;max-width:min(92vw,380px);padding:8px 12px;border:1px solid var(--border-color,#334155);border-radius:9px;background:var(--bg-secondary,#111827);color:var(--text-primary,#e5e7eb);font:12px/1.45 system-ui,sans-serif;box-shadow:0 4px 18px #0002;';
      document.body.appendChild(el);
    }
    return el;
  }
  let statusTimeout = null;
  function setStatus(message, ok=false) {
    const el=ensureStatus(); el.style.display='block'; el.textContent=message;
    el.style.borderColor=ok?'#10b981':'#f59e0b';
    if (statusTimeout) clearTimeout(statusTimeout);
    statusTimeout = setTimeout(() => { if (el) el.style.display = 'none'; }, ok ? 3000 : 4000);
  }
  function liveLabel(node, text) {
    if (!node) return;
    let badge=document.getElementById('investopak-live-quote-badge');
    if (!badge) { badge=document.createElement('span'); badge.id='investopak-live-quote-badge'; badge.style.cssText='display:inline-block;margin-left:8px;padding:2px 6px;border:1px solid #10b981;border-radius:5px;font-size:11px;font-weight:600;color:#10b981;'; node.appendChild(badge); }
    badge.textContent=text;
  }
  // ---- KSE-100: one renderer for the dashboard, market overview and pattern terminal ----------------
  const MONTHS=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const shortDate=iso=>{ const m=/^(\d{4})-(\d{2})-(\d{2})/.exec(iso||''); return m?`${+m[3]} ${MONTHS[+m[2]-1]} ${m[1]}`:''; };
  const BADGE='display:inline-block;margin-left:8px;padding:1px 6px;border-radius:4px;font-size:.62rem;font-weight:700;letter-spacing:.03em;vertical-align:middle;';
  function kseBadge(q) {
    if (q.is_live) return `<span style="${BADGE}background:rgba(16,185,129,.12);color:#10b981;border:1px solid rgba(16,185,129,.3)">LIVE</span>`;
    const when=shortDate(q.as_of_date);
    return `<span style="${BADGE}background:rgba(148,163,184,.14);color:#94a3b8;border:1px solid rgba(148,163,184,.3)">LAST CLOSE${when?' · '+when:''}</span>`;
  }
  async function updateKse() {
    const dash=document.getElementById('dashboard-kse100-price');
    const term=document.getElementById('terminal-kse100-price');
    const moVal=document.getElementById('mo-kse100-val'), moSub=document.getElementById('mo-kse100-sub'), moBadge=document.getElementById('mo-kse100-badge');
    if (!dash && !term && !moVal) return;
    try {
      const q=await getJSON(`${API}/quote/KSE100`);
      const ch=Number(q.change_pct ?? 0), hasCh=q.change_pct!=null;
      const cls=ch>0?'bullish':ch<0?'bearish':'sideways', arrow=ch>0?'▲ +':ch<0?'▼ ':'';
      const tip=q.is_live
        ? `Source: ${q.source} · ${q.timestamp||'timestamp not supplied'}`
        : `Not live: ${q.live_error||'market closed'}. Showing the last official close${q.as_of_date?' ('+shortDate(q.as_of_date)+')':''}.`;
      [dash,term].forEach(node=>{
        if(!node) return;
        node.dataset.owner='live-market'; node.dataset.live=q.is_live?'1':'0';   // other scripts must not overwrite this
        node.classList.remove('bullish','bearish','sideways'); node.classList.add(cls);
        node.innerHTML=`${fmt(q.last)} ${hasCh?arrow+Math.abs(ch).toFixed(2)+'%':''}${kseBadge(q)}`;
        node.title=tip;
      });
      if (moVal) { moVal.dataset.owner='live-market'; moVal.textContent=fmt(q.last); moVal.title=tip; }
      if (moSub) { moSub.dataset.owner='live-market'; moSub.innerHTML=hasCh?`<span class="${cls}">${arrow}${Math.abs(ch).toFixed(2)}%</span> ${q.is_live?'live':'since previous close'}`:''; }
      if (moBadge) moBadge.textContent=q.is_live?'LIVE':'LAST CLOSE';
      // Only speak up when a live feed was expected but is not working; a quiet "last close" after the bell is normal.
      if (q.is_live) setStatus(`Live KSE-100 · ${q.source}`,true);
      else if (q.live_error && q.market_open) setStatus(`KSE-100 live feed unavailable (${q.live_error}). Showing last close.`);
    } catch(e) {
      [dash,term].forEach(node=>{ if(node){ node.dataset.live='0'; node.innerHTML=`<span style="opacity:.7">Unavailable</span>${kseBadge({is_live:false})}`; node.title=e.message; }});
      if (moVal) moVal.textContent='—';
      setStatus(`KSE-100 unavailable: ${e.message}. Check that the backend is running.`);
    }
  }
  async function updateStockRows() {
    const rows=[...document.querySelectorAll('#all-stocks-table-body tr.stock-row')];
    if (!rows.length) return;
    const tickers=rows.map(row=>row.querySelector('td:nth-child(2) strong')?.textContent?.trim().toUpperCase()).filter(Boolean).slice(0,25);
    if (!tickers.length) return;
    try {
      const payload=await getJSON(`${API}/quotes?symbols=${encodeURIComponent(tickers.join(','))}`);
      const bySymbol=new Map((payload.quotes||[]).map(q=>[String(q.symbol).toUpperCase(),q]));
      rows.forEach(row=>{
        const ticker=row.querySelector('td:nth-child(2) strong')?.textContent?.trim().toUpperCase();
        const q=bySymbol.get(ticker); if(!q) return;
        const price=row.querySelector('td:nth-child(5)'); const change=row.querySelector('td:nth-child(6)');
        if(price) { price.textContent=`Rs ${fmt(q.last)}`; price.title=`Live quote at ${q.timestamp} (${q.source})`; }
        if(change && q.change_pct != null) { const n=Number(q.change_pct); change.textContent=pct(n); change.classList.remove('bullish','bearish','sideways'); change.classList.add(n>0?'bullish':n<0?'bearish':'sideways'); change.title=`Live change · ${q.timestamp}`; }
      });
      setStatus(`Live quotes updated for ${bySymbol.size}/${tickers.length} visible stocks`,bySymbol.size>0);
    } catch(e) { setStatus(`Stock quotes unavailable: ${e.message}. Showing existing dataset values, not live quotes.`); }
  }
  async function updateSelectedStock() {
    const params=new URLSearchParams(location.search);
    const header=document.getElementById('stock-price-header');
    let ticker=(params.get('ticker')||'').trim().toUpperCase();
    if(!ticker && document.getElementById('stock-report-title')) ticker=(document.getElementById('stock-report-title').textContent.match(/^[A-Z0-9.\-]+/)||[])[0]||'';
    ticker=ticker.replace(/(NC|XD|XR|XB|SPOT)$/,'').trim();
    if(!ticker || !header) return;
    try {
      const q=await getJSON(`${API}/quote/${encodeURIComponent(ticker)}`);
      const ch=Number(q.change_pct ?? 0);
      header.textContent=`Rs ${fmt(q.last)} ${pct(ch)} today`;
      header.classList.remove('bullish','bearish','sideways'); header.classList.add(ch>0?'bullish':ch<0?'bearish':'sideways');
      liveLabel(header,'LIVE'); header.title=`${q.source} · ${q.timestamp}`;
      setStatus(`${ticker} live quote updated · ${q.source}`,true);
    } catch(e) {
      liveLabel(header,'LIVE UNAVAILABLE');
      header.title=`No verified live quote received for ${ticker}: ${e.message}. Historical candles remain historical.`;
      setStatus(`${ticker} live quote unavailable. Existing price display is not confirmed live.`);
    }
  }
  async function updateHealth() {
    try {
      const s=await getJSON(`${API}/status`);
      const el=document.getElementById('investopak-live-status');
      if (s.configured) {
        if (el) el.style.display='none';
      } else {
        setStatus(`Live feed status: ${s.provider || 'Offline'}`);
      }
    } catch(e) {
      // Backend not running or offline; ignore or suppress
    }
  }
  async function refresh() {
    await Promise.allSettled([updateKse(),updateStockRows(),updateSelectedStock()]);
  }
  document.addEventListener('DOMContentLoaded',()=>{
    updateHealth(); refresh();
    setInterval(refresh,15000);
    // The all-stocks table is rendered asynchronously by its page script.
    const table=document.getElementById('all-stocks-table-body');
    if(table && window.MutationObserver) new MutationObserver(()=>updateStockRows()).observe(table,{childList:true,subtree:true});
  });
})();
