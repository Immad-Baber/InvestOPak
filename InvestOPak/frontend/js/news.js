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

    // Which news is shown in a stock-page News box: 'live' | 'company' | 'sector' | 'market'
    let newsScopeNote = null;

    // Module 2 article -> the card format used by renderNewsCards (all text escaped: RSS content).
    function module2ToCard(a, sector) {
        const label = { POSITIVE: 'BULLISH', NEGATIVE: 'BEARISH' }[a.sentiment] || 'NEUTRAL';
        const pub = new Date(a.publication_timestamp || Date.now());
        const days = Math.max(0, Math.floor((Date.now() - pub.getTime()) / 86400000));
        const esc2 = v => String(v ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
        return {
            source: esc2(a.source),
            sentiment: label,
            confidence: Math.round(100 * (a.sentiment_confidence || 0)),
            title: esc2(a.clean_headline),
            summary: `Published ${isNaN(pub) ? 'recently' : pub.toISOString().slice(0, 10)}`,
            url: /^https?:\/\//i.test(a.original_url || '') ? esc2(a.original_url) : '#',
            sectors: esc2((a.sectors || []).join(', ') || sector || 'PSX Macro'),
            stocks: (a.tickers && a.tickers.length) ? a.tickers.map(esc2) : ['KSE100'],
            time_ago: days === 0 ? 'Today' : days === 1 ? 'Yesterday' : `${days} days ago`,
        };
    }

    // Stock pages: when no live headline names the stock, use Module 2's stored news
    // (company -> sector -> market-wide, labelled). Returns null if Module 2 is not running.
    async function fetchModule2News(limit, ticker) {
        const host = (location.hostname && location.hostname !== 'localhost') ? location.hostname : '127.0.0.1';
        const base = window.MODULE2_API_BASE || `http://${host}:8002`;
        try {
            const res = await fetch(`${base}/api/module2/news/${encodeURIComponent(ticker)}?limit=${limit}&fallback=sector`);
            if (!res.ok) return null;
            const data = await res.json();
            newsScopeNote = { scope: data.news_scope || 'company', sector: data.sector || '' };
            return (data.items || []).map(a => module2ToCard(a, data.sector));
        } catch (err) {
            return null;
        }
    }

    async function fetchLiveNews(limit = 15, ticker = null) {
        const tickerQs = ticker ? `&ticker=${encodeURIComponent(ticker)}` : '';
        newsScopeNote = null;
        try {
            const res = await fetch(`${API_BASE}/api/news/live?limit=${limit}${tickerQs}`);
            if (res.ok) {
                const data = await res.json();
                if (Array.isArray(data) && data.length > 0) {
                    if (ticker) newsScopeNote = { scope: 'live' };
                    return data;
                }
                if (Array.isArray(data) && ticker) {
                    // No live headline names this stock: fall back to Module 2's stored news.
                    const m2 = await fetchModule2News(limit, ticker);
                    return m2 !== null ? m2 : data;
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

        let html = '';
        if (ticker && newsScopeNote && newsScopeNote.scope !== 'live') {
            const msg = newsScopeNote.scope === 'company'
                ? `Recent articles about ${ticker} from the news archive (no live headline today).`
                : newsScopeNote.scope === 'sector'
                    ? `No article mentions ${ticker} directly &middot; showing ${newsScopeNote.sector} sector news.`
                    : `No article mentions ${ticker} directly &middot; showing market-wide news.`;
            html += `<div style="font-size:0.78rem; color:var(--text-muted, #94a3b8); margin:0 0 0.6rem;">
                        <i class="fas fa-info-circle" style="margin-right:0.35rem;"></i>${msg}</div>`;
        }
        html += '<div class="news-grid">';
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
    // Module 2: FinBERT Sentiment Widget (stock detail page)
    // Module 2 runs as its own service on port 8002 (its `config` package would
    // clash with backend/config.py if mounted inside the main backend).
    // Start it with:
    //   python -m uvicorn api.app:app --app-dir "module 2 news sentiment analysis" --port 8002
    // Field names match api/schemas.py: windows['7d'|'30d'] with article_count,
    // net_sentiment_score (-1..+1), average_confidence (0..1).
    // =========================================================================
    // Same machine the page came from; "localhost" is mapped to 127.0.0.1 because on Windows it is
    // tried as IPv6 first and each refused attempt costs ~2 seconds.
    const MODULE2_BASE = window.MODULE2_API_BASE ||
        `http://${(location.hostname && location.hostname !== 'localhost') ? location.hostname : '127.0.0.1'}:8002`;
    const HIGH_CONF = 0.75;  // per-article confidence below this is shown as low confidence
    const SENT_COLORS = {
        POSITIVE: ['#10b981', 'rgba(16,185,129,0.12)'],
        NEGATIVE: ['#ef4444', 'rgba(239,68,68,0.12)'],
        NEUTRAL:  ['#f59e0b', 'rgba(245,158,11,0.12)'],
    };

    // Headlines come from external RSS feeds: always escape before inserting into the page.
    function esc(value) {
        return String(value ?? '').replace(/[&<>"']/g, ch => (
            { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
        ));
    }
    function safeUrl(url) {
        return /^https?:\/\//i.test(url || '') ? url : '#';
    }
    function labelFromScore(score) {
        if (score >= 0.15) return 'POSITIVE';
        if (score <= -0.15) return 'NEGATIVE';
        return 'NEUTRAL';
    }
    function sentimentChip(label, extra) {
        const [color, bg] = SENT_COLORS[label] || SENT_COLORS.NEUTRAL;
        return `<span style="font-size:0.68rem; font-weight:700; padding:0.1rem 0.45rem; border-radius:4px; color:${color}; background:${bg};">${esc(label)}${extra ? ' ' + esc(extra) : ''}</span>`;
    }
    function windowBox(name, w) {
        if (!w || !w.article_count) {
            return `<div style="padding:0.6rem 0.9rem; border-radius:8px; border:1px dashed var(--border-color,#cbd5e1); text-align:center;">
                        <div style="font-size:0.7rem; color:var(--text-muted);">${name}</div>
                        <div style="font-size:0.8rem; color:var(--text-muted);">no linked news</div></div>`;
        }
        const score = w.net_sentiment_score || 0;
        const label = labelFromScore(score);
        const [color, bg] = SENT_COLORS[label];
        return `<div style="padding:0.6rem 0.9rem; border-radius:8px; background:${bg}; border:1px solid ${color}30; text-align:center;">
                    <div style="font-size:0.7rem; color:var(--text-muted);">${name}</div>
                    <div style="font-size:1.35rem; font-weight:800; color:${color};">${score > 0 ? '+' : ''}${score.toFixed(2)}</div>
                    <div style="font-size:0.68rem; font-weight:700; color:${color};">${label}</div>
                    <div style="font-size:0.65rem; color:var(--text-muted);">${w.article_count} articles · conf ${(100 * (w.average_confidence || 0)).toFixed(0)}%</div>
                </div>`;
    }

    async function loadFinBERTSentiment(ticker) {
        const body = document.getElementById('finbert-sentiment-body');
        const badge = document.getElementById('finbert-model-badge');
        if (!body) return;
        let sRes, nRes;
        try {
            [sRes, nRes] = await Promise.all([
                fetch(`${MODULE2_BASE}/api/module2/sentiment/${encodeURIComponent(ticker)}`),
                fetch(`${MODULE2_BASE}/api/module2/news/${encodeURIComponent(ticker)}?limit=5&fallback=sector`),
            ]);
        } catch (netErr) {
            // fetch() itself failed: nothing is listening on that address (server not started).
            console.warn('InvestOPak: Module 2 not reachable:', netErr);
            body.innerHTML = `<div style="text-align:center; padding:1rem; color:var(--text-muted); font-size:0.82rem;">
                <i class="fas fa-exclamation-triangle" style="margin-right:0.4rem;"></i>
                Module 2 sentiment service is not running on ${esc(MODULE2_BASE)}.<br>
                <span style="font-size:0.72rem;">Start it with <code>start_investopak.bat</code>, or in the Module 2 folder:
                <code>py -m uvicorn api.app:app --port 8002</code></span>
            </div>`;
            return;
        }
        try {
            // 404 = stock is outside the news registry: no company scores, but still show market news.
            const inRegistry = sRes.status !== 404;
            if (inRegistry && !sRes.ok) throw new Error(`HTTP ${sRes.status}`);
            const data = inRegistry ? await sRes.json() : { aggregation: { windows: {} } };
            const news = nRes.ok ? await nRes.json() : { items: [], news_scope: 'company' };
            const scope = news.news_scope || 'company';
            const listTitle = scope === 'sector'
                ? `No news mentions ${esc(ticker)} directly &middot; latest ${esc(news.sector)} sector news`
                : scope === 'market'
                    ? `No news mentions ${esc(ticker)} directly &middot; latest market-wide news`
                    : 'Latest linked headlines';
            const windows = (data.aggregation || {}).windows || {};
            if (badge && data.model_version) badge.textContent = `Model: ${data.model_version}`;

            const items = (news.items || []).map(a => {
                const conf = a.sentiment_confidence || 0;
                const low = conf < HIGH_CONF;
                const date = (a.publication_timestamp || '').slice(0, 10);
                return `<li style="display:flex; gap:0.5rem; align-items:flex-start; padding:0.4rem 0; border-top:1px solid var(--border-color,#e2e8f0); ${low ? 'opacity:0.65;' : ''}">
                            ${sentimentChip(a.sentiment, low ? '(low conf)' : `${(100 * conf).toFixed(0)}%`)}
                            <div style="flex:1; font-size:0.78rem;">
                                <a href="${esc(safeUrl(a.original_url))}" target="_blank" rel="noopener noreferrer" style="color:var(--text-primary); text-decoration:none;">${esc(a.clean_headline)}</a>
                                <div style="font-size:0.66rem; color:var(--text-muted);">${esc(a.source)} · ${esc(date)}</div>
                            </div></li>`;
            }).join('');

            body.innerHTML = `
                <div style="display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:0.6rem; margin-bottom:0.6rem;">
                    ${windowBox('Last 7 days', windows['7d'])}
                    ${windowBox('Last 30 days', windows['30d'])}
                </div>
                <div style="font-size:0.72rem; font-weight:700; color:var(--text-secondary); margin-bottom:0.2rem;">${listTitle}</div>
                <ul style="list-style:none; margin:0; padding:0;">${items || '<li style="font-size:0.78rem; color:var(--text-muted);">No headlines linked to this company yet.</li>'}</ul>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:0.6rem;">
                    <span style="font-size:0.65rem; color:var(--text-muted);">Data up to ${esc((data.data_freshness_latest_timestamp || '').slice(0, 16).replace('T', ' '))} PKT</span>
                    <button type="button" id="module2-refresh-btn" style="font-size:0.72rem; padding:0.25rem 0.6rem; border-radius:6px; border:1px solid var(--border-color,#cbd5e1); background:transparent; color:var(--text-primary); cursor:pointer;">↻ Fetch today's news</button>
                </div>`;

            document.getElementById('module2-refresh-btn').addEventListener('click', async (ev) => {
                const btn = ev.currentTarget;
                btn.disabled = true;
                btn.textContent = 'Fetching… (FinBERT scoring)';
                try {
                    const r = await fetch(`${MODULE2_BASE}/api/module2/sentiment/refresh`, { method: 'POST' });
                    const rep = await r.json();
                    btn.textContent = `+${rep.new_articles_scored || 0} new articles`;
                    setTimeout(() => loadFinBERTSentiment(ticker), 800);
                } catch (e) {
                    btn.textContent = 'Refresh failed';
                    btn.disabled = false;
                }
            });
        } catch (err) {
            // The server answered, but the response could not be shown: report the real reason.
            console.warn('InvestOPak: Module 2 sentiment widget error:', err);
            body.innerHTML = `<div style="text-align:center; padding:1rem; color:var(--text-muted); font-size:0.82rem;">
                <i class="fas fa-exclamation-triangle" style="margin-right:0.4rem;"></i>
                Module 2 answered but the sentiment could not be displayed: ${esc(err && err.message ? err.message : err)}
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