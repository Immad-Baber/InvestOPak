const $ = s => document.querySelector(s);
const components = [
 ['data_loader','Market data loader','CSV discovery, parsing and OHLCV cleanup.','01','implemented'],
 ['indicators','Indicator library','RSI, MACD, Bollinger, EMA, ADX, OBV, ATR and Stochastic.','02','implemented'],
 ['hmm_regime','Regime detection','Three-state HMM ensemble with as-of truncation and deterministic seeds.','03','implemented'],
 ['walk_forward_evaluation','Walk-forward evaluation','Chronological HMM vs SMA200 evaluation and prediction logging.','04','partial'],
 ['model_selection','HMM state selection','AIC/BIC comparison across candidate state counts.','05','partial'],
 ['backtester','Backtesting core','Next-session positions, turnover costs and risk metrics.','06','implemented'],
 ['genetic_optimizer','GA-lite optimiser','Seeded search with chronological holdout and preset comparisons.','07','partial'],
 ['tests','Automated tests','Unit and regression checks for timing, repair and reproducibility.','08','partial']
];
const titles={code_present:'Code present',tested:'Tested',tested_with_example_artifact:'Tested + example artifact',needs_runtime_validation:'Needs runtime validation',implemented_not_run:'Implemented · not run',partially_passed_hmm_tests_skipped:'Partial test pass · HMM tests skipped',planned:'Planned'};
async function refresh(){
 const connection=$('#connection');
 try{
  const [health,status,artifactData]=await Promise.all([fetch('/api/health').then(r=>{if(!r.ok)throw Error('API unavailable');return r.json()}),fetch('/api/engine/status').then(r=>r.json()),fetch('/api/engine/artifacts').then(r=>r.json())]);
  connection.className='pill ok';connection.textContent='● API connected';$('#stock-count').textContent=health.stocks_available;
  $('#component-grid').innerHTML=components.map(([key,name,desc,num,defaultStatus])=>{const exists=status.components?.[key];const state=exists?(status.component_status?.[key]||'code_present'):'planned';const cssState=(state==='tested'||state==='tested_with_example_artifact')?'implemented':(state==='planned'?'planned':'partial');return `<article class="component"><div class="component-top"><span class="symbol">${num}</span><span class="status ${cssState}">${titles[state]||'Needs review'}</span></div><h3>${name}</h3><p>${desc}</p></article>`}).join('');
  $('#data-detail').innerHTML=`<div class="data-row"><span>Symbols discovered</span><strong>${health.stocks_available}</strong></div><div class="data-row"><span>Last recorded test run</span><strong>${status.validation?.passed??'—'} passed / ${status.validation?.skipped??'—'} skipped</strong></div><div class="data-row"><span>Configured directory</span><strong>${escapeHtml(health.data_dir)}</strong></div><div class="data-row"><span>Skipped CSV files</span><strong>${health.skipped_files?.length??0}</strong></div><div class="data-row"><span>Engine status</span><strong>${status.status==='ok'?'API healthy':'Check API'}</strong></div>`;
  const arts=artifactData.items||[];
  $('#artifact-list').innerHTML=arts.length?arts.map(a=>`<a class="artifact" href="/${a.path}" target="_blank"><span class="file-icon">${a.path.endsWith('.json')?'JSON':'MD'}</span><span><strong>${escapeHtml(a.name)}</strong><small>${escapeHtml(a.path)} · ${Math.max(1,Math.round(a.bytes/1024))} KB</small></span><span class="arrow">↗</span></a>`).join(''):`<div class="empty">No research artifacts have been generated yet. Run the evaluation or optimiser commands from the project root.</div>`;
 }catch(e){connection.className='pill bad';connection.textContent='● API offline';$('#component-grid').innerHTML='<div class="empty">The frontend is loaded, but the API is offline. Start it with <code>uvicorn backend.main:app --reload --port 8000</code> from the repository root.</div>';$('#data-detail').innerHTML='<div class="empty">No live inventory until the API is reachable.</div>';$('#artifact-list').innerHTML='<div class="empty">Start the backend to inspect live status.</div>';$('#stock-count').textContent='—';}
}
function escapeHtml(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
$('#refresh').addEventListener('click',refresh);document.querySelectorAll('[data-copy]').forEach(b=>b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(b.dataset.copy);b.textContent='Copied ✓';setTimeout(()=>b.textContent='Copy',1400)}catch{b.textContent='Select command above'}}));refresh();
