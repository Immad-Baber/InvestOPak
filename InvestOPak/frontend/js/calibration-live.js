/**
 * InvestOPak Live Calibration & System Accuracy Engine
 * Connects calibration.html directly to GET /api/calibration
 * Renders data-driven model comparison, dynamic 10-bin reliability diagrams,
 * and empirical per-regime diagnostic breakdowns.
 */
(function() {
    'use strict';

    let calibrationData = null;
    let activeReliabilityModel = 'raw_hmm'; // 'raw_hmm' | 'pooled_scalar' | 'base_rate' | 'pooled_regime' | 'regime_specific'

    function safeVal(val, decimals = 4, suffix = '') {
        if (val === null || val === undefined || isNaN(val)) return '—';
        return Number(val).toFixed(decimals) + suffix;
    }

    function safePct(val, decimals = 1) {
        if (val === null || val === undefined || isNaN(val)) return '—';
        return (Number(val) * 100).toFixed(decimals) + '%';
    }

    async function fetchCalibrationData() {
        const loadingEl = document.getElementById('calibration-loading');
        const errorEl = document.getElementById('calibration-error');
        const contentEl = document.getElementById('calibration-content');

        if (loadingEl) loadingEl.style.display = 'block';
        if (errorEl) errorEl.style.display = 'none';
        if (contentEl) contentEl.style.display = 'none';

        try {
            // Works when the page is opened through the backend (localhost:8000) AND from Live Server / file://.
            const base = (location.protocol === 'file:' || (location.port && location.port !== '8000')) ? 'http://localhost:8000' : '';
            const apiLink = document.querySelector('a[href="/api/calibration"]');
            if (apiLink) apiLink.href = base + '/api/calibration';
            const [res, benchRes] = await Promise.all([
                fetch(base + '/api/calibration?bins=10'),
                fetch(base + '/api/system/benchmarks').catch(() => null),
            ]);
            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.detail || `Calibration API error (HTTP ${res.status})`);
            }
            const data = await res.json();
            const bench = (benchRes && benchRes.ok) ? await benchRes.json().catch(() => null) : null;
            calibrationData = data;

            if (loadingEl) loadingEl.style.display = 'none';
            if (contentEl) contentEl.style.display = 'block';

            renderLiveDashboard(data, bench);
        } catch (err) {
            console.error('Failed to load calibration data:', err);
            if (loadingEl) loadingEl.style.display = 'none';
            if (errorEl) {
                errorEl.style.display = 'block';
                const msgEl = document.getElementById('calibration-error-msg');
                if (msgEl) msgEl.textContent = (err && err.message === 'Failed to fetch')
                    ? 'Could not reach the backend. Start it (uvicorn backend.main:app --port 8000) and open http://localhost:8000/calibration.html'
                    : (err.message || 'Could not connect to calibration API endpoint.');
            }
        }
    }

    function renderLiveDashboard(data, bench) {
        const oos = data.out_of_sample_comparison || {};
        const models = oos.models || {};
        const period = oos.evaluation_period || 'Historical Walk-Forward';
        const heldOutN = oos.held_out_count || data.resolved_count || 0;

        // 0. Populate Real Audited HMM Walk-Forward Accuracy & Multi-Model Banner (Zero Static Values)
        const setTxt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
        const wfAll = bench?.hmm_walkforward?.all_stocks || {};
        const wfKse = bench?.hmm_walkforward?.kse100 || {};
        const ft5 = bench?.frozen_technical_only?.['5d'] || {};
        const ft10 = bench?.frozen_technical_only?.['10d'] || {};
        const fnd = bench?.fundamental_v2_1 || {};
        const nlp = bench?.finbert_nlp || {};

        if (wfAll.accuracy_pct != null) {
            setTxt('wf-hmm-all-acc', `${Number(wfAll.accuracy_pct).toFixed(2)}%`);
            setTxt('wf-hmm-all-meta', `${wfAll.stocks_tested || '--'} PSX stocks · ${Number(wfAll.days_checked || 0).toLocaleString()} stock-days · Simple rule: ${wfAll.simple_rule_pct ?? '--'}%`);
        }
        if (wfKse.accuracy_pct != null) {
            setTxt('wf-hmm-kse-acc', `${Number(wfKse.accuracy_pct).toFixed(2)}%`);
            setTxt('wf-hmm-kse-meta', `${Number(wfKse.days_checked || 0).toLocaleString()} trading days · Kappa: ${wfKse.kappa != null ? Number(wfKse.kappa).toFixed(4) : '--'} · Simple rule: ${wfKse.simple_rule_pct ?? '--'}%`);
        }
        if (wfAll.ece != null) {
            setTxt('wf-hmm-all-ece', `ECE ${(Number(wfAll.ece) * 100).toFixed(2)}%`);
            setTxt('wf-hmm-all-cal-meta', `Brier ${wfAll.brier != null ? Number(wfAll.brier).toFixed(4) : '--'} · AUC ${wfAll.auc_roc != null ? Number(wfAll.auc_roc).toFixed(4) : '--'} · κ ${wfAll.kappa != null ? Number(wfAll.kappa).toFixed(4) : '--'}`);
        }
        const p5 = ft5.model_acc != null ? `${(Number(ft5.model_acc) * 100).toFixed(2)}%` : '--';
        const p10 = ft10.model_acc != null ? `${(Number(ft10.model_acc) * 100).toFixed(2)}%` : '--';
        const pFnd = fnd.test_accuracy_pct != null ? `${Number(fnd.test_accuracy_pct).toFixed(2)}%` : '--';
        const pNlp = nlp.accuracy_pct != null ? `${Number(nlp.accuracy_pct).toFixed(1)}%` : '--';
        setTxt('wf-other-models-acc', `5D ${p5} · 10D ${p10}`);
        setTxt('wf-other-models-meta', `Fundamental 120D: ${pFnd} · FinBERT NLP: ${pNlp}`);

        // 0b. Populate Dynamic Prose Spans in Section 4 (Zero Hardcoded Percentages)
        const rawM = models.raw_hmm || {};
        const plattM = models.pooled_scalar || {};
        const baseM = models.base_rate || {};
        if (rawM.ece != null && plattM.ece != null) {
            setTxt('calib-prose-ece', `ECE reduced from ${(Number(rawM.ece) * 100).toFixed(2)}% to ${(Number(plattM.ece) * 100).toFixed(2)}%`);
        }
        if (baseM.ece != null) {
            setTxt('calib-prose-base-ece', `${(Number(baseM.ece) * 100).toFixed(2)}%`);
        }
        if (data.hit_rate_pct != null) {
            setTxt('calib-prose-hitrate', `${Number(data.hit_rate_pct).toFixed(2)}%`);
            setTxt('calib-prose-fallback', `${Number(data.hit_rate_pct).toFixed(2)}%`);
        }
        if (plattM.brier_score != null && baseM.brier_score != null && plattM.log_loss != null && baseM.log_loss != null) {
            setTxt('calib-prose-brier-ll', `does not materially beat Brier (${Number(plattM.brier_score).toFixed(4)} vs ${Number(baseM.brier_score).toFixed(4)}) or Log Loss (${Number(plattM.log_loss).toFixed(4)} vs ${Number(baseM.log_loss).toFixed(4)})`);
        }
        const aucs = Object.values(models).map(m => m?.auc_roc).filter(v => v != null && Number.isFinite(Number(v))).map(Number);
        if (aucs.length) {
            setTxt('calib-prose-auc-range', `${Math.min(...aucs).toFixed(4)} and ${Math.max(...aucs).toFixed(4)}`);
        }
        if (wfAll.accuracy_pct != null) {
            setTxt('calib-prose-wf-acc', `${Number(wfAll.accuracy_pct).toFixed(2)}%`);
            setTxt('calib-prose-wf-base', `${Number(wfAll.accuracy_pct).toFixed(2)}%`);
        }
        if (wfAll.stocks_tested != null) setTxt('calib-prose-wf-stocks', String(wfAll.stocks_tested));
        if (wfAll.auc_roc != null) setTxt('calib-prose-wf-auc', Number(wfAll.auc_roc).toFixed(4));
        if (wfAll.days_checked != null) setTxt('calib-prose-wf-days', Number(wfAll.days_checked).toLocaleString());

        // 1. Update Hero Metadata Strip
        const periodEl = document.getElementById('live-eval-period');
        if (periodEl) periodEl.textContent = period;

        const heldOutEl = document.getElementById('live-held-out-count');
        if (heldOutEl) heldOutEl.textContent = `${heldOutN} Predictions`;

        const totalResolvedEl = document.getElementById('live-total-resolved');
        if (totalResolvedEl) totalResolvedEl.textContent = `${data.resolved_count || 0} Total Evaluated`;

        // 2. Render Model Comparison Table
        renderModelComparisonTable(models, heldOutN, period);

        // 3. Render Regime Breakdown
        renderRegimeBreakdown(data);

        // 4. Render Dynamic Reliability Diagram
        renderReliabilityDiagram(activeReliabilityModel);
    }

    function renderModelComparisonTable(models, heldOutN, period) {
        const tbody = document.getElementById('live-model-comparison-tbody');
        if (!tbody) return;

        const modelKeys = [
            { key: 'raw_hmm', name: 'Raw HMM Confidence', desc: 'Ensemble GaussianHMM soft-vote posterior probability (uncalibrated)', icon: 'fa-brain' },
            { key: 'base_rate', name: 'Historical Base Rate Baseline', desc: 'Prior expanding-window empirical hit rate (uninformative baseline)', icon: 'fa-chart-line' },
            { key: 'pooled_scalar', name: 'Pooled Scalar Platt Scaling', desc: 'L2-regularized logistic calibration on logit(p) across all regimes', icon: 'fa-scale-balanced', recommended: true },
            { key: 'pooled_regime', name: 'Pooled Platt + Regime Dummy', desc: 'Pooled logistic calibration with Bullish & Bearish dummy variables', icon: 'fa-layer-group' },
            { key: 'regime_specific', name: 'Regime-Specific Platt Scaling', desc: 'Separate logistic calibrators trained per regime (with fallback)', icon: 'fa-diagram-project' }
        ];

        let html = '';
        modelKeys.forEach((m, idx) => {
            const mod = models[m.key] || {};
            const brier = mod.brier_score;
            const logLoss = mod.log_loss;
            const ece = mod.ece;
            const auc = mod.auc_roc;

            // Badges / Highlights
            let brierBadge = '—';
            if (brier !== undefined && brier !== null) {
                const brierClass = brier <= 0.25 ? 'matrix-badge bullish' : 'matrix-badge bearish';
                brierBadge = `<span class="${brierClass}">${Number(brier).toFixed(4)}</span>`;
            }

            let eceBadge = '—';
            if (ece !== undefined && ece !== null) {
                const eceClass = ece <= 0.05 ? 'matrix-badge bullish' : (ece <= 0.15 ? 'matrix-badge neutral' : 'matrix-badge bearish');
                eceBadge = `<span class="${eceClass}">${(Number(ece) * 100).toFixed(2)}%</span>`;
            }

            let aucBadge = '—';
            if (auc !== undefined && auc !== null) {
                // AUC around 0.50 denotes chance
                aucBadge = `<span class="matrix-badge neutral" title="AUC ~0.50 denotes zero directional discrimination (chance level)">${Number(auc).toFixed(4)}</span>`;
            }

            const recTag = m.recommended ? '<span class="badge bullish-badge" style="margin-left:6px;font-size:0.68rem;"><i class="fas fa-check"></i> Best ECE</span>' : '';

            html += `
                <tr style="${m.recommended ? 'background: rgba(16, 185, 129, 0.04); font-weight: 500;' : ''}">
                    <td>
                        <div style="font-weight: 700; color: var(--text-primary); display: flex; align-items: center; gap: 6px;">
                            <i class="fas ${m.icon}" style="color: var(--accent-color);"></i>
                            <span>${m.name}</span>
                            ${recTag}
                        </div>
                        <div style="font-size: 0.72rem; color: var(--text-muted); margin-top: 2px;">${m.desc}</div>
                    </td>
                    <td class="text-center font-mono">${brierBadge}</td>
                    <td class="text-center font-mono">${safeVal(logLoss, 4)}</td>
                    <td class="text-center font-mono">${eceBadge}</td>
                    <td class="text-center font-mono">${aucBadge}</td>
                    <td class="text-center font-mono" style="font-size: 0.8rem; color: var(--text-secondary);">${heldOutN}</td>
                </tr>
            `;
        });

        tbody.innerHTML = html;
    }

    function renderRegimeBreakdown(data) {
        const perRegime = data.per_regime || {};
        const oos = data.out_of_sample_comparison || {};
        const oosPerRegime = oos.per_regime || {};

        const configs = [
            { key: 'Bullish', icon: 'fa-arrow-trend-up', color: '#10b981', target: 'Subsequent 20-day return > 0%' },
            { key: 'Bearish', icon: 'fa-arrow-trend-down', color: '#ef4444', target: 'Subsequent 20-day return < 0%' },
            { key: 'Sideways', icon: 'fa-arrows-left-right', color: '#d97706', target: '|Subsequent 20-day return| < 3%' }
        ];

        const container = document.getElementById('live-regime-cards-container');
        if (!container) return;

        let html = '';
        configs.forEach(c => {
            const reg = perRegime[c.key] || {};
            const oosReg = oosPerRegime[c.key] || {};
            const hitRatePct = reg.hit_rate_pct != null ? `${reg.hit_rate_pct.toFixed(1)}%` : '—';
            const count = reg.count || 0;
            const oosCount = oosReg.count || 0;
            const brier = reg.brier_score != null ? Number(reg.brier_score).toFixed(4) : '—';
            const ece = reg.ece != null ? `${(Number(reg.ece) * 100).toFixed(1)}%` : '—';

            html += `
                <div style="background: var(--bg-tertiary); border: 1px solid var(--border-color); border-radius: var(--radius-md); padding: 1rem; border-top: 3px solid ${c.color};">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <div style="font-weight: 700; font-size: 0.95rem; color: var(--text-primary); display: flex; align-items: center; gap: 6px;">
                            <i class="fas ${c.icon}" style="color: ${c.color};"></i>
                            <span>${c.key} Regime</span>
                        </div>
                        <span class="badge" style="background: rgba(0,0,0,0.06); font-size: 0.72rem; color: var(--text-secondary);">N = ${count}</span>
                    </div>
                    <div style="font-size: 0.72rem; color: var(--text-muted); margin-bottom: 0.75rem; line-height: 1.3;">
                        <strong>Target:</strong> ${c.target}
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; margin-bottom: 0.5rem;">
                        <div style="background: var(--bg-secondary); padding: 0.4rem 0.6rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
                            <div style="font-size: 0.68rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Empirical Hit Rate</div>
                            <div style="font-size: 1.15rem; font-weight: 800; color: ${c.color};">${hitRatePct}</div>
                        </div>
                        <div style="background: var(--bg-secondary); padding: 0.4rem 0.6rem; border-radius: var(--radius-sm); border: 1px solid var(--border-subtle);">
                            <div style="font-size: 0.68rem; color: var(--text-muted); text-transform: uppercase; font-weight: 600;">Raw HMM ECE</div>
                            <div style="font-size: 1.15rem; font-weight: 700; color: var(--text-primary);">${ece}</div>
                        </div>
                    </div>
                    <div style="font-size: 0.70rem; color: var(--text-secondary); display: flex; justify-content: space-between; padding-top: 4px; border-top: 1px dashed var(--border-color);">
                        <span>Brier Error: <strong class="font-mono">${brier}</strong></span>
                        <span>Held-out: <strong class="font-mono">${oosCount}</strong></span>
                    </div>
                </div>
            `;
        });

        container.innerHTML = html;
    }

    function renderReliabilityDiagram(modelKey) {
        if (!calibrationData) return;
        activeReliabilityModel = modelKey;

        // Update model button states
        document.querySelectorAll('.rel-model-btn').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.model === modelKey);
        });

        const oos = calibrationData.out_of_sample_comparison || {};
        const models = oos.models || {};
        const activeModelObj = models[modelKey] || {};
        const table = activeModelObj.reliability_table || calibrationData.reliability_table || [];

        // 1. Draw Canvas Chart
        drawReliabilityCanvas(table, activeModelObj.label || modelKey, activeModelObj.ece);

        // 2. Render Bin Table
        renderReliabilityBinTable(table, activeModelObj);
    }

    function drawReliabilityCanvas(table, modelLabel, ece) {
        const canvas = document.getElementById('reliability-chart-canvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;

        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        ctx.scale(dpr, dpr);

        const w = rect.width;
        const h = rect.height;

        ctx.clearRect(0, 0, w, h);

        const padLeft = 56;
        const padRight = 30;
        const padTop = 35;
        const padBottom = 45;

        const plotW = w - padLeft - padRight;
        const plotH = h - padTop - padBottom;

        // Theme colors
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        const gridColor = isDark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.06)';
        const textColor = isDark ? '#94a3b8' : '#64748b';
        const axisColor = isDark ? 'rgba(255, 255, 255, 0.2)' : 'rgba(0, 0, 0, 0.2)';

        // 1. Gridlines & Axes
        ctx.strokeStyle = gridColor;
        ctx.lineWidth = 1;
        ctx.font = '10px monospace';
        ctx.fillStyle = textColor;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';

        for (let i = 0; i <= 5; i++) {
            const frac = i / 5;
            const y = padTop + plotH * (1 - frac);
            ctx.beginPath();
            ctx.moveTo(padLeft, y);
            ctx.lineTo(w - padRight, y);
            ctx.stroke();
            ctx.fillText(frac.toFixed(1), padLeft - 8, y);
        }

        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        for (let i = 0; i <= 5; i++) {
            const frac = i / 5;
            const x = padLeft + plotW * frac;
            ctx.beginPath();
            ctx.moveTo(x, padTop);
            ctx.lineTo(x, padTop + plotH);
            ctx.stroke();
            ctx.fillText(frac.toFixed(1), x, padTop + plotH + 8);
        }

        // Axis Titles
        ctx.font = '11px Plus Jakarta Sans, sans-serif';
        ctx.fillStyle = isDark ? '#cbd5e1' : '#334155';
        ctx.textAlign = 'center';
        ctx.fillText('Mean Predicted Confidence (Bin Center)', padLeft + plotW / 2, h - 16);

        ctx.save();
        ctx.translate(14, padTop + plotH / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center';
        ctx.fillText('Observed Accuracy (Hit Rate)', 0, 0);
        ctx.restore();

        // 2. Diagonal Reference Line for Perfect Calibration (y = x)
        ctx.strokeStyle = '#10b981';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(padLeft, padTop + plotH);
        ctx.lineTo(padLeft + plotW, padTop);
        ctx.stroke();
        ctx.setLineDash([]);

        // Label on diagonal line
        ctx.font = '9px Plus Jakarta Sans, sans-serif';
        ctx.fillStyle = '#10b981';
        ctx.textAlign = 'left';
        ctx.fillText('Perfect Calibration (y = x)', padLeft + plotW * 0.52, padTop + plotH * 0.44);

        // 3. Render Reliability Bins (Bars / Points with Calibration Gap)
        if (!Array.isArray(table) || table.length === 0) return;

        const binWidthPx = plotW / table.length;

        table.forEach((b, idx) => {
            const binLower = b.bin_lower != null ? b.bin_lower : (idx / 10);
            const binUpper = b.bin_upper != null ? b.bin_upper : ((idx + 1) / 10);
            const binCenter = (binLower + binUpper) / 2;
            const count = b.count || 0;

            const xCenter = padLeft + plotW * binCenter;

            if (count > 0 && b.observed_accuracy !== null && b.mean_confidence !== null) {
                const predX = padLeft + plotW * b.mean_confidence;
                const obsY = padTop + plotH * (1 - b.observed_accuracy);
                const perfectY = padTop + plotH * (1 - b.mean_confidence);

                // Calibration Gap Bar (red / shaded vertical connector)
                ctx.strokeStyle = 'rgba(239, 68, 68, 0.6)';
                ctx.lineWidth = Math.max(3, Math.min(8, binWidthPx * 0.35));
                ctx.beginPath();
                ctx.moveTo(predX, perfectY);
                ctx.lineTo(predX, obsY);
                ctx.stroke();

                // Observed Accuracy Point
                ctx.fillStyle = '#1d4ed8';
                ctx.beginPath();
                const radius = Math.min(8, Math.max(4, Math.sqrt(count) * 1.5));
                ctx.arc(predX, obsY, radius, 0, Math.PI * 2);
                ctx.fill();
                ctx.strokeStyle = '#ffffff';
                ctx.lineWidth = 1.5;
                ctx.stroke();

                // Sample Count Tag above point
                ctx.font = '9px monospace';
                ctx.fillStyle = textColor;
                ctx.textAlign = 'center';
                ctx.fillText(`n=${count}`, predX, obsY - radius - 3);
            }
        });

        // Diagram Title & Active Model Info
        ctx.font = 'bold 12px Plus Jakarta Sans, sans-serif';
        ctx.fillStyle = isDark ? '#f8fafc' : '#0f172a';
        ctx.textAlign = 'left';
        ctx.fillText(`${modelLabel} ${ece != null ? `(ECE: ${(ece * 100).toFixed(2)}%)` : ''}`, padLeft, padTop - 14);
    }

    function renderReliabilityBinTable(table, modelObj) {
        const tbody = document.getElementById('live-bin-table-tbody');
        if (!tbody) return;

        if (!Array.isArray(table) || table.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center" style="color:var(--text-muted);">No bin data available.</td></tr>';
            return;
        }

        let html = '';
        table.forEach(b => {
            const count = b.count || 0;
            const isEmpty = count === 0;
            const meanConf = b.mean_confidence != null ? Number(b.mean_confidence).toFixed(4) : '—';
            const obsAcc = b.observed_accuracy != null ? Number(b.observed_accuracy).toFixed(4) : '—';
            const gap = b.calibration_gap != null ? `${(Number(b.calibration_gap) * 100).toFixed(2)}%` : '—';

            let gapColor = 'var(--text-secondary)';
            if (b.calibration_gap !== null && !isEmpty) {
                if (b.calibration_gap <= 0.05) gapColor = 'var(--bullish)';
                else if (b.calibration_gap <= 0.15) gapColor = 'var(--neutral)';
                else gapColor = 'var(--bearish)';
            }

            html += `
                <tr style="${isEmpty ? 'opacity: 0.4;' : ''}">
                    <td class="font-mono"><strong>${b.bin_range || `Bin ${b.bin_index}`}</strong></td>
                    <td class="text-center font-mono">${count}</td>
                    <td class="text-center font-mono">${meanConf}</td>
                    <td class="text-center font-mono">${obsAcc}</td>
                    <td class="text-center font-mono" style="font-weight: 700; color: ${gapColor};">${gap}</td>
                    <td class="text-center" style="font-size: 0.72rem; color: var(--text-muted);">
                        ${isEmpty ? 'Empty Bin (No Observations)' : (b.calibration_gap <= 0.05 ? 'Well Calibrated' : 'Calibration Gap')}
                    </td>
                </tr>
            `;
        });

        tbody.innerHTML = html;
    }

    // Attach Event Listeners
    function setupEventListeners() {
        const refreshBtn = document.getElementById('btn-refresh-calibration');
        if (refreshBtn) {
            refreshBtn.addEventListener('click', () => fetchCalibrationData());
        }

        const retryBtn = document.getElementById('btn-retry-calibration');
        if (retryBtn) {
            retryBtn.addEventListener('click', () => fetchCalibrationData());
        }

        // Model selector buttons for Reliability Diagram
        document.querySelectorAll('.rel-model-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const model = e.currentTarget.dataset.model;
                if (model) renderReliabilityDiagram(model);
            });
        });

        // Window resize re-draws canvas chart
        window.addEventListener('resize', () => {
            if (calibrationData) renderReliabilityDiagram(activeReliabilityModel);
        });
    }

    document.addEventListener('DOMContentLoaded', () => {
        setupEventListeners();
        fetchCalibrationData();
    });
})();
