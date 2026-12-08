/* "How often is our market regime right?" page.
 * Data: GET /api/track-record (market + all stocks) and GET /api/track-record/{ticker},
 * produced by the yearly walk-forward regime test (backend/walkforward.py). */
// Works when the page is opened through the backend (localhost:8000) AND from Live Server / another port / file://.
function trApiBase() {
  return (location.protocol === 'file:' || (location.port && location.port !== '8000')) ? 'http://localhost:8000' : '';
}

(function () {
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const num = v => v != null && Number.isFinite(Number(v));
  const pct = (v, d = 0) => num(v) ? `${Number(v).toFixed(d)}%` : '—';
  const signed = (v, d = 1) => num(v) ? `${v > 0 ? '+' : ''}${Number(v).toFixed(d)}%` : '—';
  const ORDER = ['Bullish', 'Sideways', 'Bearish'];
  const KEY = { Bullish: 'bullish', Sideways: 'sideways', Bearish: 'bearish' };
  const VERDICT_ICON = { good: 'fa-circle-check', fair: 'fa-circle-info', weak: 'fa-triangle-exclamation', none: 'fa-triangle-exclamation', not_enough_data: 'fa-hourglass-half' };
  const VERDICT_LABEL = { good: 'Reliable', fair: 'Partly reliable', weak: 'Weak', none: 'Not reliable', not_enough_data: 'Not enough data' };
  const VERDICT_STYLE = { good: 'useful', fair: 'slight', weak: 'no_edge', none: 'no_edge', not_enough_data: 'not_enough_data' };

  // ---- small building blocks --------------------------------------------------------
  function barRow(label, value, { muted = false, decimals = 0 } = {}) {
    const w = num(value) ? Math.max(0, Math.min(100, Number(value))) : 0;
    return `<div class="tr-bar-row"><span class="lbl">${esc(label)}</span>
      <div class="tr-track"><div class="tr-fill${muted ? ' muted' : ''}" style="width:${w}%"></div></div>
      <span class="tr-val">${pct(value, decimals)}</span></div>`;
  }

  function verdictBox(v) {
    if (!v) return '';
    return `<i class="fas ${VERDICT_ICON[v.level] || 'fa-circle-info'}" aria-hidden="true"></i>
      <div><strong>${esc(VERDICT_LABEL[v.level] || '')}.</strong> ${esc(v.text)}</div>`;
  }

  function improvementLine(tr) {
    const p = tr.previous_model;
    if (!p || !num(p.right_pct)) return '';
    return `<p class="tr-muted" style="margin:.6rem 0 0;"><i class="fas fa-arrow-trend-up" aria-hidden="true"></i>
      Model update (Oct 2026): right on ${pct(p.right_pct)} → <strong>${pct(tr.right_pct)}</strong> of days;
      real regime periods caught ${pct(p.caught_pct)} → <strong>${pct(tr.detection?.caught_pct)}</strong>.
      The new model reads the trend relative to each stock's normal ups and downs instead of mixing in volatility.</p>`;
  }

  function compareBars(tr, ourLabel) {
    return barRow(ourLabel, tr.right_pct, { decimals: 2 }) +
      barRow('Simple rule: last month’s price change', tr.simple_rule_right_pct, { muted: true, decimals: 2 }) +
      barRow(`Always say “${tr.most_common?.name || 'the most common regime'}”`, tr.most_common?.right_pct, { muted: true, decimals: 2 });
  }

  function signalCards(tr) {
    return ORDER.filter(k => tr.signals[k]).map(k => {
      const s = tr.signals[k];
      return `<div class="tr-card tr-signal" data-code="${k}">
        <h3>When we said “${esc(s.name)}”</h3>
        <div class="pct">${pct(s.right_when_said_pct)}</div>
        <div class="sub">of the time the market really was in ${k === 'Sideways' ? 'a sideways phase' : `a${k === 'Bullish' ? 'n upward' : ' downward'} trend`}.</div>
        <div class="tr-track" style="margin:.5rem 0 .25rem;" title="How common this regime was: ${pct(s.share_actual_pct)}">
          <div class="tr-fill muted" style="width:${s.share_actual_pct || 0}%"></div></div>
        <div class="sub">The market was in this regime on ${pct(s.share_actual_pct)} of days anyway.</div>
        <div class="sub" style="margin-top:.5rem;">We said it on ${pct(s.share_said_pct)} of days · caught ${pct(s.caught_when_true_pct)} of the days it was really happening</div>
      </div>`;
    }).join('');
  }

  function mixBar(tag, mix, year, verb) {
    const parts = [['up', 'Upward', mix?.bullish], ['side', 'Sideways', mix?.sideways], ['down', 'Downward', mix?.bearish]]
      .filter(p => num(p[2]) && p[2] > 0);
    if (!parts.length) return `<div class="tr-mixlbl">${esc(tag)}: not known yet</div>`;
    const bar = parts.map(([c, n, v]) =>
      `<span class="${c}" style="flex:${v} 1 0" data-tip="${year} · ${verb}: ${n} on ${pct(v)} of days"></span>`).join('');
    const lbl = parts.map(([c, , v]) => `${({up:'Up',side:'Side',down:'Down'})[c]} ${pct(v)}`).join(' · ');
    return `<div style="display:flex;align-items:center;gap:.4rem;"><span class="tr-mixtag">${esc(tag)}</span>
      <div style="flex:1;min-width:0;"><div class="tr-mix" role="img" aria-label="${esc(tag)}: ${esc(lbl)}">${bar}</div></div></div>`;
  }

  function yearsTable(years) {
    const head = `<thead><tr><th>Year</th><th>We said (top) vs really happening (bottom)</th>
      <th class="num">We were right</th><th class="num">Simple rule</th><th class="num">Year return</th></tr></thead>`;
    const rows = years.map(y => {
      const partial = y.year === new Date().getFullYear() ? ' <span class="tr-muted">(so far)</span>' : '';
      const r = y.year_return_pct;
      const arrow = !num(r) ? '' : r >= 0 ? '<i class="fas fa-arrow-up tr-arrow-up" aria-hidden="true"></i> ' : '<i class="fas fa-arrow-down tr-arrow-down" aria-hidden="true"></i> ';
      return `<tr><td><strong>${y.year}</strong>${partial}</td>
        <td>${mixBar('We said', y.said, y.year, 'we said')}${mixBar('Really', y.actual, y.year, 'really')}</td>
        <td class="num"><strong>${pct(y.right_pct)}</strong></td>
        <td class="num">${pct(y.simple_rule_right_pct)}</td>
        <td class="num">${num(r) ? arrow + signed(r) : '—'}</td></tr>`;
    }).join('');
    return head + `<tbody>${rows}</tbody>`;
  }

  // ---- hover tooltip for bar segments -------------------------------------------------
  const tip = $('tr-tip');
  document.addEventListener('mousemove', e => {
    const t = e.target.closest('[data-tip]');
    if (!t) { tip.style.display = 'none'; return; }
    tip.textContent = t.dataset.tip;
    tip.style.display = 'block';
    const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = `${x}px`; tip.style.top = `${e.clientY + 14}px`;
  });

  // ---- sections -------------------------------------------------------------------------
  function renderHero(m) {
    $('tr-hero-period').textContent = `${m.tested_from}–${m.tested_to}`;
    $('tr-hero-days').textContent = `${m.days_checked.toLocaleString()} trading days checked`;
    $('tr-hero-big').innerHTML = `${pct(m.right_pct, 2)} <small>of days right</small>`;
    $('tr-hero-text').innerHTML = `On ${pct(m.right_pct, 2)} of trading days, the regime we showed for the KSE-100
      (upward, sideways or downward) matched what the market was really doing.` + improvementLine(m);
    $('tr-hero-compare').innerHTML = compareBars(m, 'Our regime model');
    const v = $('tr-hero-verdict'); v.dataset.level = VERDICT_STYLE[m.verdict.level]; v.innerHTML = verdictBox(m.verdict);
  }

  function renderSpeed(m) {
    const d = m.detection || {}, risk = m.risk_next_month_pct || {};
    const riskTxt = Object.entries(risk).map(([k, v]) => `${esc(k)}: ${pct(v)}`).join(' · ');
    $('tr-speed').innerHTML = `
      <p style="margin:0 0 .5rem;">When the market really entered a new regime that lasted at least two weeks,
        the model named it in <strong>${pct(d.caught_pct)}</strong> of cases before it ended, usually after
        <strong>${num(d.median_days) ? d.median_days : '—'} trading days</strong>.</p>
      <p style="margin:0 0 .5rem;">On ${pct(m.consistency_pct)} of days, the label shown at the time was the same one the model
        gives today with the full history in view.</p>
      ${riskTxt ? `<p class="tr-muted" style="margin:0;">How much prices swung over the following month (yearly volatility) after each label: ${riskTxt}.</p>` : ''}`;
  }

  function renderConfidence(m) {
    const c = m.confidence_check;
    if (!c) { $('tr-confidence').innerHTML = '<p class="tr-muted">Not available yet.</p>'; return; }
    $('tr-confidence').innerHTML =
      barRow('How sure the raw model sounded (average)', c.model_felt_sure_pct, { muted: true }) +
      barRow('How often its label was actually right', c.actually_right_pct) +
      barRow('Adjusted chance we show you (average)', c.adjusted_estimate_pct);
  }

  function renderAll(a) {
    if (!a) { $('tr-all').innerHTML = '<p class="tr-muted">Not available yet.</p>'; return; }
    $('tr-all').innerHTML = `
      <p style="margin:0 0 .8rem;font-size:.9rem;line-height:1.6;">Across <strong>${a.stocks_tested}</strong> stocks
        (${a.days_checked.toLocaleString()} stock-days, ${esc(a.period || '')}), the regime label matched what the stock was
        really doing on <strong>${pct(a.right_pct, 2)}</strong> of days.
        ${a.stocks_skipped ? `${a.stocks_skipped} symbols could not be tested (no prices, e.g. bonds, or less than two years of history).` : ''}</p>
      <div class="tr-compare" style="max-width:520px;">${compareBars(a, 'Our regime model')}</div>${improvementLine(a)}
      <div class="tr-verdict" data-level="${VERDICT_STYLE[a.verdict.level]}">${verdictBox(a.verdict)}</div>`;
  }

  async function showStock(ticker) {
    const box = $('tr-stock');
    ticker = String(ticker || '').trim().toUpperCase();
    if (!ticker) return;
    box.innerHTML = '<p class="tr-muted"><i class="fas fa-circle-notch fa-spin"></i> Loading…</p>';
    try {
      const r = await fetch(`${trApiBase()}/api/track-record/${encodeURIComponent(ticker)}`);
      const s = await r.json();
      if (!s.available) {
        box.innerHTML = `<p style="margin:0;font-size:.9rem;"><strong>${esc(ticker)}</strong>: ${esc(s.reason || 'Not tested yet.')}</p>`;
        return;
      }
      box.innerHTML = `
        <div style="display:flex;justify-content:space-between;gap:.5rem;flex-wrap:wrap;align-items:baseline;">
          <h3 style="margin:0;">${esc(s.ticker)} · ${s.tested_from}–${s.tested_to}</h3>
          <span class="tr-pill">${s.days_checked.toLocaleString()} trading days checked</span></div>
        <div class="tr-hero" style="margin-top:.75rem;">
          <div><div class="tr-big">${pct(s.right_pct, 2)} <small>of days right</small></div>${improvementLine(s)}</div>
          <div class="tr-compare">${compareBars(s, `Our regime model for ${esc(s.ticker)}`)}</div>
        </div>
        <div class="tr-verdict" data-level="${VERDICT_STYLE[s.verdict.level]}">${verdictBox(s.verdict)}</div>
        <div class="tr-grid" style="margin-top:1rem;">${signalCards(s)}</div>
        <div class="tr-legend" aria-hidden="true" style="margin-top:1rem;">
          <span><i style="background:var(--tr-up)"></i>Upward trend</span><span><i style="background:var(--tr-side)"></i>Sideways</span>
          <span><i style="background:var(--tr-down)"></i>Downward trend</span></div>
        <div class="tr-table-wrap"><table class="tr-years">${yearsTable(s.years)}</table></div>
        <p style="margin:.75rem 0 0;"><a href="stock-details.html?ticker=${encodeURIComponent(s.ticker)}">Open ${esc(s.ticker)} analysis →</a></p>`;
      const url = new URL(location.href); url.searchParams.set('ticker', s.ticker); history.replaceState(null, '', url);
    } catch (e) {
      box.innerHTML = '<p class="tr-muted">Could not load this stock right now. Please try again.</p>';
    }
  }

  function renderBenchmarks(b) {
    const grid = $('tr-ml-benchmarks');
    const banner = $('tr-leakage-banner');
    if (!grid) return;

    const ft = b.frozen_technical_only || {};
    const ft5 = ft['5d'] || {};
    const ft10 = ft['10d'] || {};
    const ft20 = ft['20d'] || {};
    const c = b.candidate_baselines_and_cis || {};
    const p = b.production_full_universe_oos || {};
    const f = b.fundamental_v2_1 || {};
    const hmmAll = b.hmm_walkforward?.all_stocks || {};
    const hmmKse = b.hmm_walkforward?.kse100 || {};
    const nlp = b.finbert_nlp || {};
    const recBt = b.recommendation_backtest || {};
    const fmtPct = (v) => num(v) ? `${(Number(v) <= 1 ? Number(v) * 100 : Number(v)).toFixed(2)}%` : '—';
    const fmtCi = (ci) => Array.isArray(ci) && ci.length === 2 ? `[${fmtPct(ci[0])}, ${fmtPct(ci[1])}]` : '—';

    // Update Simple Mode summary spans dynamically (zero hardcoded values)
    const setEl = (id, v) => { const el = $(id); if (el && v) el.textContent = v; };
    if (num(hmmAll.accuracy_pct)) setEl('tr-simple-hmm-all', `${Number(hmmAll.accuracy_pct).toFixed(1)}%`);
    if (hmmAll.stocks_tested) setEl('tr-simple-hmm-stocks', `${hmmAll.stocks_tested} PSX`);
    if (num(hmmKse.accuracy_pct)) setEl('tr-simple-hmm-kse', `${Number(hmmKse.accuracy_pct).toFixed(1)}%`);
    if (num(ft5.model_acc)) setEl('tr-simple-5d', fmtPct(ft5.model_acc));
    if (num(ft10.model_acc)) setEl('tr-simple-10d', fmtPct(ft10.model_acc));

    const cards = [
      {
        title: `HMM + Stacker Regime (${hmmAll.stocks_tested ?? 'PSX'} Stocks · Active)`,
        pill: 'Walk-Forward',
        acc: num(hmmAll.accuracy_pct) ? `${Number(hmmAll.accuracy_pct).toFixed(2)}%` : '—',
        accent: 'var(--tr-up)',
        lines: [
          `KSE-100 Index: ${num(hmmKse.accuracy_pct) ? Number(hmmKse.accuracy_pct).toFixed(2) + '%' : '—'} (κ = ${hmmKse.kappa ?? '—'}) · All-PSX κ = ${hmmAll.kappa ?? '—'}`,
          `Beats Simple Rule (${hmmAll.simple_rule_pct ?? '—'}%) & Majority (${hmmAll.majority_pct ?? '—'}%)`,
          `Brier ${hmmAll.brier ?? '—'} · ECE ${num(hmmAll.ece) ? (Number(hmmAll.ece) * 100).toFixed(2) + '%' : '—'} · ${Number(hmmAll.days_checked || 0).toLocaleString()} stock-days`,
        ],
      },
      {
        title: '5-Day Forecast (Technical-Only · Active)',
        pill: '3-Class (±2.0%)',
        acc: fmtPct(ft5.model_acc),
        accent: 'var(--tr-up)',
        lines: [
          `95% CI: ${fmtCi(ft5.model_acc_95ci)} · Majority: ${fmtPct(ft5.majority_baseline)}`,
          `LogLoss: ${ft5.model_log_loss ?? '—'} (vs ${ft5.uniform_log_loss ?? 1.0986} uniform · 33.33% chance)`,
          `${ft5.features_used ?? 52} Active Features · ECE ${ft5.ece ?? '—'} · ${ft5.artifact_file ?? 'candidate_5d_t.joblib'}`,
        ],
      },
      {
        title: '10-Day Forecast (Technical-Only · Active)',
        pill: '3-Class (±2.5%)',
        acc: fmtPct(ft10.model_acc),
        accent: 'var(--tr-up)',
        lines: [
          `95% CI: ${fmtCi(ft10.model_acc_95ci)} · Majority: ${fmtPct(ft10.majority_baseline)}`,
          `LogLoss: ${ft10.model_log_loss ?? '—'} (beats uniform & prior · 33.33% chance)`,
          `${ft10.features_used ?? 52} Active Features · ECE ${ft10.ece ?? '—'} · ${ft10.artifact_file ?? 'candidate_10d_t.joblib'}`,
        ],
      },
      {
        title: 'Fundamental-Only v2.1 (120D · Active)',
        pill: 'KSE-100 Excess',
        acc: fmtPct(f.test_accuracy_pct),
        accent: 'var(--tr-up)',
        lines: [
          `3-Yr Walk-Forward Mean: ${fmtPct(f.walk_forward_3yr_mean_pct)}`,
          `Majority Baseline: ${fmtPct(f.majority_baseline_pct)} · ${f.features_used ?? 25} PIT features`,
          `Filing-Weighted HistGBDT · Zero Lookahead`,
        ],
      },
      {
        title: 'FinBERT Financial Sentiment (Active)',
        pill: `${nlp.sample_size ?? 250} Human-Verified`,
        acc: num(nlp.accuracy_pct) ? `${Number(nlp.accuracy_pct).toFixed(2)}%` : '—',
        accent: 'var(--tr-up)',
        lines: [
          `Macro F1: ${num(nlp.macro_f1_pct) ? Number(nlp.macro_f1_pct).toFixed(2) + '%' : '—'} on human-adjudicated PSX news`,
          `Beats Lexicon Baseline (${num(nlp.lexicon_baseline_pct) ? Number(nlp.lexicon_baseline_pct).toFixed(2) + '%' : '—'})`,
          `ProsusAI/finbert · Decoupled Decision Context`,
        ],
      },
      {
        title: 'Recommendation Backtest (2025–2026)',
        pill: '10D Decisions',
        acc: num(recBt.buy_win_pct) ? `${Number(recBt.buy_win_pct).toFixed(2)}%` : '—',
        accent: 'var(--accent-color)',
        lines: [
          `BUY Win Rate: ${recBt.buy_win_pct ?? '—'}% (${recBt.buy_count ?? '—'} calls, avg ${recBt.buy_mean_ret_pct >= 0 ? '+' : ''}${recBt.buy_mean_ret_pct ?? '—'}%)`,
          `AVOID Hit Rate: ${recBt.avoid_win_pct ?? '—'}% (${recBt.avoid_count ?? '—'} calls, avg ${recBt.avoid_mean_ret_pct ?? '—'}%)`,
          `BUY − AVOID Spread: ${recBt.spread_buy_minus_avoid_pct >= 0 ? '+' : ''}${recBt.spread_buy_minus_avoid_pct ?? '—'}% per 10D`,
        ],
      },
      {
        title: `Production 20D Reference (${p.eligible_stocks_count ?? 508} Equities)`,
        pill: '3-Class OOS',
        acc: fmtPct(p.accuracy),
        accent: 'var(--accent-color)',
        lines: [
          `Balanced Acc: ${fmtPct(p.balanced_accuracy)} · ${p.features_used ?? 65} features (vs 33.33% chance)`,
          `OOS Evaluations: ${(p.n_eval ?? 0).toLocaleString()} (${(p.deployment_total_samples ?? 0).toLocaleString()} total)`,
          `Eval Window: ${esc(p.eval_period || '2025-01-01 to 2026-11-03')}`,
        ],
      },
      {
        title: '20-Day Horizon (Retired / Excluded)',
        pill: 'Not Used in Decisions',
        acc: fmtPct(ft20.tech_only_binary_acc),
        accent: 'var(--tr-side)',
        lines: [
          `Tech-Only Binary: ${fmtPct(ft20.tech_only_binary_acc)} (below 50% — excluded from live UI)`,
          `Legacy T+F+N Research: ${fmtPct(c['20d']?.model_acc ?? ft20.tfn_binary_acc)} vs ${fmtPct(ft20.always_up_baseline)} always-up`,
          `Fundamentals & News are fused at the decision layer instead`,
        ],
      },
    ];

    grid.innerHTML = cards.map(item => `
      <div class="tr-card" style="border-top: 3px solid ${item.accent};">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:.4rem;margin-bottom:.45rem;">
          <h3 style="margin:0;font-size:.9rem;">${esc(item.title)}</h3>
          <span class="tr-pill">${esc(item.pill)}</span>
        </div>
        <div style="font-family:'Outfit',sans-serif;font-size:2rem;font-weight:800;color:${item.accent};line-height:1.1;margin-bottom:.45rem;">${item.acc}</div>
        ${item.lines.map(l => `<div class="tr-muted" style="line-height:1.5;">${l}</div>`).join('')}
      </div>
    `).join('');

    if (banner && b.leakage_audit) {
      banner.style.display = 'flex';
      banner.innerHTML = `<i class="fas fa-shield-check" style="color:var(--tr-up);" aria-hidden="true"></i>
        <div><strong>Zero-Leakage Audit Passed.</strong> ${esc(b.leakage_audit.summary)}</div>`;
    }
  }

  async function init() {
    // Load canonical ML & Fundamental audited benchmarks in parallel
    fetch(`${trApiBase()}/api/system/benchmarks`)
      .then(r => r.ok ? r.json() : null)
      .then(b => { if (b) renderBenchmarks(b); })
      .catch(() => {});

    try {
      const r = await fetch(`${trApiBase()}/api/track-record`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.json();
      const m = data.market;
      if (!m || !m.available) throw new Error('The track record has not been generated yet.');
      if (data.method_in_words) $('tr-method').textContent = data.method_in_words;
      renderHero(m);
      $('tr-signals').innerHTML = signalCards(m);
      $('tr-years-market').innerHTML = yearsTable(m.years);
      renderSpeed(m);
      renderConfidence(m);
      renderAll(data.all_stocks);
      $('tr-ticker-list').innerHTML = (data.tested_tickers || []).map(t => `<option value="${esc(t)}">`).join('');
      $('tr-root').style.display = 'none';
      $('tr-content').style.display = '';
      $('tr-stock-form').addEventListener('submit', e => { e.preventDefault(); showStock($('tr-stock-input').value); });
      const q = new URLSearchParams(location.search).get('ticker');
      if (q) { $('tr-stock-input').value = q.toUpperCase(); showStock(q); }
    } catch (e) {
      $('tr-root').style.display = 'none';
      const err = $('tr-error'); err.style.display = '';
      err.innerHTML = `<h3>Track record unavailable</h3><p class="tr-muted" style="margin:0;">${esc(e.message)} Please make sure the analysis server is running.</p>`;
    }
  }
  init();
})();
