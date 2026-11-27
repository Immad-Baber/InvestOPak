/**
 * InvestOPak Live Financial News & FinBERT Catalysts Module
 * 
 * Fetches real-time Pakistan market feeds (Business Recorder, Express Tribune, Dawn),
 * renders responsive live news cards on dashboard.html with NLP FinBERT sentiment,
 * sector categorization, and PSX stock links.
 */

(function () {
    'use strict';

    const API_BASE = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';

    // Inject dedicated modern styles
    function injectStyles() {
        if (document.getElementById('investopak-news-styles')) return;
        const style = document.createElement('style');
        style.id = 'investopak-news-styles';
        style.textContent = `
            .news-widget-wrapper {
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }
            .news-toolbar {
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.75rem;
                padding-bottom: 0.75rem;
                border-bottom: 1px solid var(--border-color, #e2e8f0);
            }
            .news-tabs {
                display: flex;
                gap: 0.35rem;
                flex-wrap: wrap;
            }
            .news-tab-btn {
                background: var(--bg-hover, #f1f5f9);
                color: var(--text-secondary, #64748b);
                border: 1px solid var(--border-color, #e2e8f0);
                padding: 0.35rem 0.75rem;
                border-radius: 9999px;
                font-size: 0.75rem;
                font-weight: 600;
                cursor: pointer;
                transition: all 0.2s ease;
            }
            .news-tab-btn:hover {
                background: var(--accent-light, rgba(59, 130, 246, 0.1));
                color: var(--accent-color, #3b82f6);
            }
            .news-tab-btn.active {
                background: var(--accent-color, #3b82f6);
                color: #ffffff;
                border-color: var(--accent-color, #3b82f6);
                box-shadow: 0 2px 8px rgba(59, 130, 246, 0.25);
            }
            .news-sync-btn {
                background: transparent;
                border: 1px solid var(--border-color, #e2e8f0);
                color: var(--text-secondary, #64748b);
                padding: 0.35rem 0.75rem;
                border-radius: 6px;
                font-size: 0.75rem;
                font-weight: 600;
                cursor: pointer;
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                transition: all 0.2s ease;
            }
            .news-sync-btn:hover {
                background: var(--bg-hover, #f1f5f9);
                color: var(--text-primary, #0f172a);
            }
            .news-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
                gap: 1rem;
            }
            .news-card-item {
                background: var(--card-bg, #ffffff);
                border: 1px solid var(--border-color, #e2e8f0);
                border-radius: 10px;
                padding: 1rem;
                display: flex;
                flex-direction: column;
                justify-content: space-between;
                transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
                position: relative;
            }
            .news-card-item:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 18px rgba(0, 0, 0, 0.06);
                border-color: var(--accent-color, #3b82f6);
            }
            .news-card-top {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.6rem;
                gap: 0.5rem;
            }
            .news-source-badge {
                font-size: 0.68rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.03em;
                color: var(--accent-color, #3b82f6);
                display: flex;
                align-items: center;
                gap: 0.35rem;
            }
            .news-live-dot {
                width: 7px;
                height: 7px;
                border-radius: 50%;
                background-color: #10b981;
                display: inline-block;
                box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
                animation: newsPulse 1.8s infinite;
            }
            @keyframes newsPulse {
                0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
                70% { transform: scale(1); box-shadow: 0 0 0 5px rgba(16, 185, 129, 0); }
                100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
            }
            .news-time-badge {
                font-size: 0.7rem;
                color: var(--text-muted, #94a3b8);
            }
            .news-sent-pill {
                font-size: 0.65rem;
                font-weight: 700;
                padding: 0.15rem 0.5rem;
                border-radius: 4px;
                text-transform: uppercase;
                letter-spacing: 0.02em;
            }
            .sent-bullish {
                background: rgba(16, 185, 129, 0.12);
                color: #10b981;
                border: 1px solid rgba(16, 185, 129, 0.25);
            }
            .sent-bearish {
                background: rgba(239, 68, 68, 0.12);
                color: #ef4444;
                border: 1px solid rgba(239, 68, 68, 0.25);
            }
            .sent-neutral {
                background: rgba(245, 158, 11, 0.12);
                color: #f59e0b;
                border: 1px solid rgba(245, 158, 11, 0.25);
            }
            .news-title {
                font-size: 0.88rem;
                font-weight: 700;
                line-height: 1.35;
                margin: 0 0 0.5rem 0;
                color: var(--text-primary, #0f172a);
            }
            .news-title a {
                color: inherit;
                text-decoration: none;
                transition: color 0.15s ease;
            }
            .news-title a:hover {
                color: var(--accent-color, #3b82f6);
            }
            .news-summary {
                font-size: 0.76rem;
                line-height: 1.45;
                color: var(--text-secondary, #64748b);
                margin-bottom: 0.75rem;
                display: -webkit-box;
                -webkit-line-clamp: 3;
                -webkit-box-orient: vertical;
                overflow: hidden;
            }
            .news-card-bottom {
                display: flex;
                flex-direction: column;
                gap: 0.45rem;
                padding-top: 0.5rem;
                border-top: 1px dashed var(--border-color, #e2e8f0);
            }
            .news-sectors {
                font-size: 0.68rem;
                color: var(--text-muted, #94a3b8);
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .news-stocks-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 0.5rem;
            }
            .news-tags-wrap {
                display: flex;
                gap: 0.3rem;
                flex-wrap: wrap;
            }
            .news-stock-tag {
                background: var(--bg-hover, #f1f5f9);
                border: 1px solid var(--border-color, #e2e8f0);
                padding: 0.12rem 0.4rem;
                border-radius: 4px;
                font-size: 0.68rem;
                font-weight: 700;
                color: var(--text-primary, #0f172a);
                text-decoration: none;
                transition: all 0.15s ease;
            }
            .news-stock-tag:hover {
                background: var(--accent-color, #3b82f6);
                color: #ffffff;
                border-color: var(--accent-color, #3b82f6);
            }
            .news-read-link {
                font-size: 0.72rem;
                font-weight: 600;
                color: var(--accent-color, #3b82f6);
                text-decoration: none;
                display: inline-flex;
                align-items: center;
                gap: 0.25rem;
            }
            .news-read-link:hover {
                text-decoration: underline;
            }
        `;
        document.head.appendChild(style);
    }

    let allNewsItems = [];
    let currentFilter = 'ALL';

    // Resolve the ticker for a widget: data-ticker="ENGRO" or data-ticker="auto" (reads ?ticker= from URL)
    function resolveTicker(target) {
        const attr = (target.getAttribute('data-ticker') || '').trim();
        if (!attr) return null;
        if (attr.toLowerCase() === 'auto') {
            const t = new URLSearchParams(window.location.search).get('ticker');
            return (t || 'ENGRO').toUpperCase();
        }
        return attr.toUpperCase();
    }

    function matchesTicker(item, ticker) {
        const t = ticker.toUpperCase();
        const variants = new Set([t, t.replace(/H$/, ''), t + 'H']);
        return (item.stocks || []).some(s => variants.has(String(s).toUpperCase()));
    }

    async function fetchLiveNews(limit = 15, ticker = null) {
        const tickerQs = ticker ? `&ticker=${encodeURIComponent(ticker)}` : '';
        try {
            const res = await fetch(`${API_BASE}/api/news/live?limit=${limit}${tickerQs}`);
            if (res.ok) {
                const data = await res.json();
                if (Array.isArray(data) && (data.length > 0 || ticker)) {
                    // For a stock page an empty list is a valid answer (no news for this stock)
                    return data;
                }
            }
        } catch (err) {
            console.warn('InvestOPak: Could not fetch from /api/news/live, trying cache fallback:', err);
        }

        // Secondary fallback to static cache
        try {
            const fallbackRes = await fetch('data/live_news_cache.json');
            if (fallbackRes.ok) {
                const cached = await fallbackRes.json();
                return ticker ? cached.filter(i => matchesTicker(i, ticker)).slice(0, limit) : cached;
            }
        } catch (err2) {
            console.error('InvestOPak: News cache load error:', err2);
        }

        return [];
    }

    function renderNewsCards(container, items, ticker = null) {
        if (!items || items.length === 0) {
            container.innerHTML = `
                <div style="text-align: center; padding: 2rem; color: var(--text-muted, #94a3b8); font-size: 0.85rem;">
                    <i class="fas fa-rss" style="font-size: 1.5rem; margin-bottom: 0.5rem; display: block; opacity: 0.5;"></i>
                    ${ticker ? 'No recent news mentioning ' + ticker + ' yet.' : 'No news articles found for this filter.'}
                </div>
            `;
            return;
        }

        let html = '<div class="news-grid">';
        items.forEach(item => {
            const sentClass = item.sentiment === 'BULLISH' ? 'sent-bullish' : (item.sentiment === 'BEARISH' ? 'sent-bearish' : 'sent-neutral');
            const stocksHtml = (item.stocks || ['KSE100']).map(s => `
                <a href="pattern-terminal.html?symbol=${encodeURIComponent(s)}" class="news-stock-tag" title="View ${s} in Pattern Terminal">
                    ${s}
                </a>
            `).join('');

            html += `
                <div class="news-card-item">
                    <div>
                        <div class="news-card-top">
                            <span class="news-source-badge">
                                <span class="news-live-dot"></span>
                                ${item.source}
                            </span>
                            <span class="news-sent-pill ${sentClass}">
                                ${item.sentiment} ${item.confidence ? item.confidence + '%' : ''}
                            </span>
                        </div>
                        <h4 class="news-title">
                            <a href="${item.url}" target="_blank" rel="noopener noreferrer">
                                ${item.title}
                            </a>
                        </h4>
                        <p class="news-summary">${item.summary || item.title}</p>
                    </div>
                    <div class="news-card-bottom">
                        <div class="news-sectors" title="${item.sectors || ''}">
                            <i class="fas fa-industry" style="opacity: 0.7; margin-right: 3px;"></i>
                            ${item.sectors || 'PSX Macro'}
                        </div>
                        <div class="news-stocks-row">
                            <div class="news-tags-wrap">
                                ${stocksHtml}
                            </div>
                            <div style="display: flex; align-items: center; gap: 0.5rem;">
                                <span class="news-time-badge"><i class="far fa-clock"></i> ${item.time_ago || 'Recent'}</span>
                                <a href="${item.url}" target="_blank" rel="noopener noreferrer" class="news-read-link" title="Read full source">
                                    <i class="fas fa-external-link-alt"></i>
                                </a>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        });
        html += '</div>';

        container.innerHTML = html;
    }

    function applyFilter(gridContainer, filter, ticker = null) {
        currentFilter = filter;
        let filtered = allNewsItems;

        if (filter === 'BRECORDER') {
            filtered = allNewsItems.filter(i => i.source.toLowerCase().includes('recorder'));
        } else if (filter === 'TRIBUNE') {
            filtered = allNewsItems.filter(i => i.source.toLowerCase().includes('tribune'));
        } else if (filter === 'DAWN') {
            filtered = allNewsItems.filter(i => i.source.toLowerCase().includes('dawn'));
        } else if (filter === 'MACRO') {
            filtered = allNewsItems.filter(i => (i.sectors || '').toLowerCase().includes('macro') || (i.sectors || '').toLowerCase().includes('geopolitics') || (i.sectors || '').toLowerCase().includes('imf'));
        } else if (filter === 'ENERGY') {
            filtered = allNewsItems.filter(i => (i.sectors || '').toLowerCase().includes('oil') || (i.sectors || '').toLowerCase().includes('energy') || (i.sectors || '').toLowerCase().includes('gas'));
        } else if (filter === 'BANKS') {
            filtered = allNewsItems.filter(i => (i.sectors || '').toLowerCase().includes('bank') || (i.sectors || '').toLowerCase().includes('financial'));
        }

        renderNewsCards(gridContainer, filtered, ticker);
    }

    async function initNewsWidgets() {
        injectStyles();

        const targets = document.querySelectorAll('[data-news]');
        if (!targets.length) return;

        for (const target of targets) {
            const limit = parseInt(target.getAttribute('data-limit') || '15', 10);
            const showTabs = target.getAttribute('data-tabs') === '1';
            const ticker = resolveTicker(target);

            target.innerHTML = `
                <div style="text-align: center; padding: 2rem; color: var(--text-muted, #94a3b8); font-size: 0.85rem;">
                    <i class="fas fa-spinner fa-spin" style="margin-right: 0.5rem;"></i> Loading live Pakistan business &amp; geopolitical news...
                </div>
            `;

            allNewsItems = await fetchLiveNews(limit, ticker);

            const wrapper = document.createElement('div');
            wrapper.className = 'news-widget-wrapper';

            let gridContainer = document.createElement('div');

            if (showTabs) {
                const toolbar = document.createElement('div');
                toolbar.className = 'news-toolbar';

                const tabs = [
                    { id: 'ALL', label: 'All Live Feeds' },
                    { id: 'BRECORDER', label: 'Business Recorder' },
                    { id: 'TRIBUNE', label: 'The Express Tribune' },
                    { id: 'DAWN', label: 'Dawn News' },
                    { id: 'MACRO', label: 'Macro & Geopolitics' },
                    { id: 'ENERGY', label: 'Energy & Oil' },
                    { id: 'BANKS', label: 'Banks & Forex' },
                ];

                const tabsWrap = document.createElement('div');
                tabsWrap.className = 'news-tabs';

                tabs.forEach(t => {
                    const btn = document.createElement('button');
                    btn.className = `news-tab-btn ${t.id === 'ALL' ? 'active' : ''}`;
                    btn.textContent = t.label;
                    btn.onclick = () => {
                        tabsWrap.querySelectorAll('.news-tab-btn').forEach(b => b.classList.remove('active'));
                        btn.classList.add('active');
                        applyFilter(gridContainer, t.id);
                    };
                    tabsWrap.appendChild(btn);
                });

                const syncBtn = document.createElement('button');
                syncBtn.className = 'news-sync-btn';
                syncBtn.innerHTML = '<i class="fas fa-sync-alt"></i> Sync Live Feeds';
                syncBtn.title = 'Refresh live feeds from Business Recorder, Tribune & Dawn';
                syncBtn.onclick = async () => {
                    syncBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Syncing...';
                    try {
                        await fetch(`${API_BASE}/api/news/sync`, { method: 'POST' });
                        allNewsItems = await fetchLiveNews(limit, ticker);
                        applyFilter(gridContainer, currentFilter, ticker);
                    } catch (e) {
                        console.warn('Sync failed:', e);
                    } finally {
                        syncBtn.innerHTML = '<i class="fas fa-check"></i> Updated';
                        setTimeout(() => {
                            syncBtn.innerHTML = '<i class="fas fa-sync-alt"></i> Sync Live Feeds';
                        }, 2000);
                    }
                };

                toolbar.appendChild(tabsWrap);
                toolbar.appendChild(syncBtn);
                wrapper.appendChild(toolbar);
            }

            wrapper.appendChild(gridContainer);
            target.innerHTML = '';
            target.appendChild(wrapper);

            applyFilter(gridContainer, 'ALL', ticker);
        }
    }

    // =========================================================================
    // Module 2: FinBERT Sentiment Summary Widget
    // Shows the REAL FinBERT ML-model sentiment (not the lexicon approximation)
    // for a stock's historical news corpus from /api/module2/sentiment/{ticker}
    // =========================================================================
    async function loadFinBERTSentiment(ticker) {
        const body = document.getElementById('finbert-sentiment-body');
        const badge = document.getElementById('finbert-model-badge');
        if (!body) return;

        try {
            const res = await fetch(`${API_BASE}/api/module2/sentiment/${ticker}`);
            if (!res.ok) {
                body.innerHTML = `<div style="text-align:center; padding:1rem; color:var(--text-muted); font-size:0.82rem;">
                    <i class="fas fa-info-circle" style="margin-right:0.4rem;"></i>
                    No FinBERT sentiment data available for ${ticker}.
                </div>`;
                return;
            }
            const data = await res.json();
            const agg = data.aggregation || {};

            // Model version badge
            if (badge && data.model_version) {
                badge.textContent = `Model: ${data.model_version}`;
            }

            // Find the best window aggregation (prefer 30d, fallback to 7d, then any)
            const windows = agg.windows || {};
            const win = windows['30'] || windows['7'] || windows['90'] || Object.values(windows)[0];

            if (!win || (win.total_articles || 0) === 0) {
                body.innerHTML = `<div style="text-align:center; padding:1rem; color:var(--text-muted); font-size:0.82rem;">
                    <i class="fas fa-info-circle" style="margin-right:0.4rem;"></i>
                    No recent articles linked to ${ticker} in the FinBERT corpus.
                </div>`;
                return;
            }

            const totalArticles = win.total_articles || 0;
            const posRatio = win.positive_ratio || 0;
            const negRatio = win.negative_ratio || 0;
            const neutRatio = win.neutral_ratio || 0;
            const meanConf = win.mean_confidence || 0;
            const compositeScore = win.composite_score != null ? win.composite_score : ((posRatio - negRatio) * 100);

            // Determine overall sentiment label and color
            let sentLabel, sentColor, sentBg;
            if (compositeScore > 15) {
                sentLabel = 'BULLISH'; sentColor = '#10b981'; sentBg = 'rgba(16,185,129,0.12)';
            } else if (compositeScore < -15) {
                sentLabel = 'BEARISH'; sentColor = '#ef4444'; sentBg = 'rgba(239,68,68,0.12)';
            } else {
                sentLabel = 'NEUTRAL'; sentColor = '#f59e0b'; sentBg = 'rgba(245,158,11,0.12)';
            }

            const windowLabel = win.window_days ? `${win.window_days}d` : '30d';

            body.innerHTML = `
                <div style="display:grid; grid-template-columns:auto 1fr; gap:1rem; align-items:center;">
                    <div style="text-align:center; padding:0.75rem 1.25rem; border-radius:var(--radius-sm,8px); background:${sentBg}; border:1px solid ${sentColor}30;">
                        <div style="font-size:1.6rem; font-weight:800; color:${sentColor};">${compositeScore > 0 ? '+' : ''}${compositeScore.toFixed(1)}</div>
                        <div style="font-size:0.72rem; font-weight:700; color:${sentColor}; letter-spacing:0.03em;">${sentLabel}</div>
                        <div style="font-size:0.65rem; color:var(--text-muted); margin-top:2px;">${windowLabel} composite</div>
                    </div>
                    <div>
                        <div style="display:flex; gap:0.5rem; margin-bottom:0.5rem; flex-wrap:wrap;">
                            <span style="font-size:0.72rem; padding:0.2rem 0.5rem; border-radius:4px; background:rgba(16,185,129,0.1); color:#10b981; font-weight:600;">
                                ↑ Positive ${(posRatio*100).toFixed(0)}%
                            </span>
                            <span style="font-size:0.72rem; padding:0.2rem 0.5rem; border-radius:4px; background:rgba(245,158,11,0.1); color:#f59e0b; font-weight:600;">
                                → Neutral ${(neutRatio*100).toFixed(0)}%
                            </span>
                            <span style="font-size:0.72rem; padding:0.2rem 0.5rem; border-radius:4px; background:rgba(239,68,68,0.1); color:#ef4444; font-weight:600;">
                                ↓ Negative ${(negRatio*100).toFixed(0)}%
                            </span>
                        </div>
                        <div style="display:flex; gap:1rem; font-size:0.72rem; color:var(--text-secondary);">
                            <span><strong>${totalArticles}</strong> articles</span>
                            <span>Confidence: <strong>${(meanConf*100).toFixed(0)}%</strong></span>
                            ${data.company_name ? `<span>Sector: <strong>${data.sector || '—'}</strong></span>` : ''}
                        </div>
                        <!-- Sentiment bar -->
                        <div style="display:flex; height:6px; border-radius:3px; overflow:hidden; margin-top:0.5rem; background:var(--bg-secondary,#f1f5f9);">
                            <div style="width:${(posRatio*100).toFixed(1)}%; background:#10b981;"></div>
                            <div style="width:${(neutRatio*100).toFixed(1)}%; background:#f59e0b;"></div>
                            <div style="width:${(negRatio*100).toFixed(1)}%; background:#ef4444;"></div>
                        </div>
                    </div>
                </div>
            `;
        } catch (err) {
            console.warn('InvestOPak: Module 2 FinBERT sentiment fetch failed:', err);
            body.innerHTML = `<div style="text-align:center; padding:1rem; color:var(--text-muted); font-size:0.82rem;">
                <i class="fas fa-exclamation-triangle" style="margin-right:0.4rem;"></i>
                FinBERT sentiment service unavailable.
            </div>`;
        }
    }

    async function initAllWidgets() {
        injectStyles();

        // Init standard live news widgets
        await initNewsWidgets();

        // If on a stock page, also load the Module 2 FinBERT sentiment
        const sentWidget = document.getElementById('finbert-sentiment-body');
        if (sentWidget) {
            const ticker = new URLSearchParams(window.location.search).get('ticker') || 'ENGRO';
            loadFinBERTSentiment(ticker.toUpperCase());
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', initAllWidgets);
    } else {
        initAllWidgets();
    }
})();