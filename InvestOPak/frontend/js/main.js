// InvestOPak Core JavaScript - Warm-Emerald Topbar Shell, Global PSX Search, Theme & Auth Hydration

(function () {
    // Immediate theme & Simple/Advanced experience mode paint to avoid flash
    try {
        const savedTheme = localStorage.getItem('theme');
        document.documentElement.setAttribute('data-theme', savedTheme === 'dark' ? 'dark' : 'light');
        const savedMode = localStorage.getItem('investopak_ui_mode');
        document.documentElement.setAttribute('data-ui-mode', savedMode === 'simple' ? 'simple' : 'advanced');
        const savedCur = localStorage.getItem('investopak_currency');
        document.documentElement.setAttribute('data-currency', savedCur === 'USD' ? 'USD' : 'PKR');
    } catch (_) {
        document.documentElement.setAttribute('data-ui-mode', 'advanced');
        document.documentElement.setAttribute('data-currency', 'PKR');
    }
})();

// Global PKR <-> USD Reporting Currency Engine
const DEFAULT_USD_PKR_RATE = 278.50;
function getInvestOPakCurrency() {
    try {
        return localStorage.getItem('investopak_currency') === 'USD' ? 'USD' : 'PKR';
    } catch (_) {
        return 'PKR';
    }
}
window.getInvestOPakCurrency = getInvestOPakCurrency;

function getUsdPkrRate() {
    try {
        const raw = Number(localStorage.getItem('investopak_usd_pkr_rate'));
        if (Number.isFinite(raw) && raw > 100 && raw < 1000) return raw;
    } catch (_) {}
    return DEFAULT_USD_PKR_RATE;
}
window.getUsdPkrRate = getUsdPkrRate;

function formatInvestOPakMoney(pkrAmount, decimals) {
    const val = Number(pkrAmount);
    if (!Number.isFinite(val)) return '--';
    const cur = getInvestOPakCurrency();
    if (cur === 'USD') {
        const usd = val / getUsdPkrRate();
        const abs = Math.abs(usd);
        const d = (decimals !== undefined) ? decimals : (abs > 0 && abs < 0.1 ? 3 : 2);
        const sign = usd < 0 ? '-' : '';
        return sign + '$' + abs.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
    }
    const d = (decimals !== undefined) ? decimals : 2;
    const sign = val < 0 ? '-' : '';
    return sign + 'Rs ' + Math.abs(val).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
}
window.formatInvestOPakMoney = formatInvestOPakMoney;

(function initGlobalCurrencyConverter() {
    const PKR_REGEX = /([+-]?\s*)(?:Rs\.?|PKR)\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)(?![A-Za-z])/g;
    const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'INPUT', 'SELECT', 'OPTION', 'CODE']);
    const origTextMap = new WeakMap();
    let isConverting = false;

    function shouldSkipNode(node) {
        let el = node && node.parentElement;
        while (el) {
            if (SKIP_TAGS.has(el.tagName)) return true;
            if (el.hasAttribute && el.hasAttribute('data-no-currency-convert')) return true;
            el = el.parentElement;
        }
        return false;
    }

    function convertStringToUsd(text, rate) {
        return text.replace(PKR_REGEX, (match, preSignRaw, numRaw) => {
            const preSign = (preSignRaw || '').trim();
            const cleanNum = String(numRaw || '').replace(/,/g, '');
            const parsed = Number(cleanNum);
            if (!Number.isFinite(parsed)) return match;
            const neg = (preSign === '-' || parsed < 0) && !(preSign === '-' && parsed < 0);
            const plus = preSign === '+' || String(numRaw).startsWith('+');
            const usdAbs = Math.abs(parsed) / rate;
            const d = (usdAbs > 0 && usdAbs < 0.1) ? 3 : 2;
            const formatted = usdAbs.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
            const signStr = neg ? '-' : (plus ? '+' : '');
            const leadSpace = (preSignRaw && preSignRaw.startsWith(' ')) ? ' ' : '';
            return leadSpace + signStr + '$' + formatted;
        });
    }

    function processTextNode(node, mode, rate) {
        if (!node || node.nodeType !== 3 || shouldSkipNode(node)) return;
        const curVal = node.nodeValue || '';
        if (mode === 'USD') {
            if (PKR_REGEX.test(curVal)) {
                PKR_REGEX.lastIndex = 0;
                origTextMap.set(node, curVal);
                const converted = convertStringToUsd(curVal, rate);
                if (converted !== curVal) node.nodeValue = converted;
            } else {
                PKR_REGEX.lastIndex = 0;
            }
        } else if (origTextMap.has(node)) {
            const orig = origTextMap.get(node);
            if (orig !== curVal) node.nodeValue = orig;
        }
    }

    function applyCurrencyToDom(root) {
        if (!root || isConverting) return;
        const mode = getInvestOPakCurrency();
        const rate = getUsdPkrRate();
        isConverting = true;
        try {
            const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
            let n;
            while ((n = walker.nextNode())) {
                processTextNode(n, mode, rate);
            }
        } finally {
            isConverting = false;
        }
    }

    function syncCurrencyPill() {
        const pill = document.getElementById('psx-currency-pill');
        if (!pill) return;
        const cur = getInvestOPakCurrency();
        const rate = getUsdPkrRate();
        if (cur === 'USD') {
            pill.style.display = 'inline-flex';
            pill.title = `Reporting in USD (1 USD = ${rate.toFixed(2)} PKR) — click to switch back to PKR in Settings`;
        } else {
            pill.style.display = 'none';
        }
    }

    function setInvestOPakCurrency(currency) {
        const clean = String(currency || '').toUpperCase() === 'USD' ? 'USD' : 'PKR';
        document.documentElement.setAttribute('data-currency', clean);
        try { localStorage.setItem('investopak_currency', clean); } catch (_) {}
        syncCurrencyPill();
        if (document.body) applyCurrencyToDom(document.body);
        window.dispatchEvent(new CustomEvent('investopak:currency', { detail: { currency: clean, rate: getUsdPkrRate() } }));
    }
    window.setInvestOPakCurrency = setInvestOPakCurrency;

    async function refreshUsdPkrRateIfStale() {
        try {
            const ts = Number(localStorage.getItem('investopak_usd_pkr_ts') || 0);
            if (Date.now() - ts < 6 * 3600 * 1000 && localStorage.getItem('investopak_usd_pkr_rate')) return;
            const ctrl = new AbortController();
            const tid = setTimeout(() => ctrl.abort(), 3500);
            const res = await fetch('https://open.er-api.com/v6/latest/USD', { signal: ctrl.signal });
            clearTimeout(tid);
            if (!res.ok) return;
            const data = await res.json();
            const pkr = Number(data?.rates?.PKR);
            if (Number.isFinite(pkr) && pkr > 100 && pkr < 1000) {
                localStorage.setItem('investopak_usd_pkr_rate', pkr.toFixed(2));
                localStorage.setItem('investopak_usd_pkr_ts', String(Date.now()));
                syncCurrencyPill();
                if (getInvestOPakCurrency() === 'USD' && document.body) {
                    // Re-apply with fresh rate using saved originals
                    isConverting = true;
                    try {
                        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
                        let n;
                        while ((n = walker.nextNode())) {
                            if (origTextMap.has(n)) {
                                n.nodeValue = convertStringToUsd(origTextMap.get(n), pkr);
                            }
                        }
                    } finally {
                        isConverting = false;
                    }
                }
                window.dispatchEvent(new CustomEvent('investopak:fxrate', { detail: { rate: pkr } }));
            }
        } catch (_) {}
    }

    document.addEventListener('DOMContentLoaded', () => {
        syncCurrencyPill();
        refreshUsdPkrRateIfStale();
        if (getInvestOPakCurrency() === 'USD') {
            applyCurrencyToDom(document.body);
        }
        const obs = new MutationObserver((mutations) => {
            if (isConverting || getInvestOPakCurrency() !== 'USD') return;
            const rate = getUsdPkrRate();
            isConverting = true;
            try {
                for (const m of mutations) {
                    if (m.type === 'characterData') {
                        processTextNode(m.target, 'USD', rate);
                    } else if (m.type === 'childList') {
                        m.addedNodes.forEach((node) => {
                            if (node.nodeType === 3) {
                                processTextNode(node, 'USD', rate);
                            } else if (node.nodeType === 1) {
                                const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
                                let t;
                                while ((t = walker.nextNode())) processTextNode(t, 'USD', rate);
                            }
                        });
                    }
                }
            } finally {
                isConverting = false;
            }
        });
        obs.observe(document.body, { childList: true, subtree: true, characterData: true });
    });
})();

function setInvestOPakUiMode(mode) {
    const clean = mode === 'simple' ? 'simple' : 'advanced';
    document.documentElement.setAttribute('data-ui-mode', clean);
    try { localStorage.setItem('investopak_ui_mode', clean); } catch (_) {}
    window.dispatchEvent(new CustomEvent('investopak:uimode', { detail: { mode: clean } }));
    setTimeout(() => window.dispatchEvent(new Event('resize')), 120);
}
window.setInvestOPakUiMode = setInvestOPakUiMode;

function isSimpleUiMode() {
    return document.documentElement.getAttribute('data-ui-mode') === 'simple';
}
window.isSimpleUiMode = isSimpleUiMode;

function toSimpleLabel(raw) {
    const text = String(raw || '').trim();
    if (!text) return '';
    const lower = text.toLowerCase();
    if (lower.includes('trending bullish') || lower === 'strong bullish') return 'Rising Trend';
    if (lower.includes('trending bearish') || lower === 'strong bearish') return 'Falling Trend';
    if (lower.includes('sideways') || lower.includes('range-bound')) return 'Calm / Flat';
    if (lower.includes('high volatility') || lower.includes('volatile')) return 'Bumpy / High Risk';
    if (lower === 'bullish' || lower === 'up') return 'Looking Up';
    if (lower === 'bearish' || lower === 'down') return 'Caution';
    if (lower === 'neutral' || lower === 'hold' || lower === 'wait') return 'Wait / Unclear';
    if (lower.includes('buy') || lower.includes('favorable') || lower.includes('accumulate')) return 'Buy / Favorable';
    if (lower.includes('avoid') || lower.includes('sell') || lower.includes('reduce')) return 'Avoid / Caution';
    return text;
}
window.toSimpleLabel = toSimpleLabel;

function toggleSidebar() {
    // Legacy compatibility no-op when topbar shell is active
    document.body.classList.toggle('sidebar-collapsed');
    setTimeout(() => window.dispatchEvent(new Event('resize')), 200);
}
window.toggleSidebar = toggleSidebar;

function getCurrentPageName() {
    const path = (window.location.pathname || '').split('/').pop() || 'index.html';
    return path.toLowerCase();
}

function getPsxMarketState() {
    // Pakistan Standard Time = UTC+5 (no DST)
    const nowUtc = new Date();
    const pktMs = nowUtc.getTime() + 5 * 60 * 60 * 1000;
    const pkt = new Date(pktMs);
    const day = pkt.getUTCDay(); // 0=Sun, 6=Sat
    const hh = pkt.getUTCHours();
    const mm = pkt.getUTCMinutes();
    const ss = pkt.getUTCSeconds();
    const mins = hh * 60 + mm;

    const pad = (n) => String(n).padStart(2, '0');
    const hr12 = hh % 12 || 12;
    const ampm = hh >= 12 ? 'PM' : 'AM';
    const timeStr = `${pad(hr12)}:${pad(mm)}:${pad(ss)} ${ampm} PKT`;

    const isWeekday = day >= 1 && day <= 5;
    // Regular PSX trading hours (Mon-Thu 09:30-15:30, Fri 09:15-16:30 approx; pre-open 09:15)
    const isOpen = isWeekday && mins >= (9 * 60 + 15) && mins < (15 * 60 + 30);

    let note = '';
    if (isOpen) {
        note = 'Regular Trading Session';
    } else if (!isWeekday) {
        note = 'Weekend · Opens Mon 09:15 AM PKT';
    } else if (mins < 9 * 60 + 15) {
        note = 'Pre-Market · Opens 09:15 AM PKT';
    } else {
        note = day === 5 ? 'Closed · Opens Mon 09:15 AM PKT' : 'Closed · Opens Tomorrow 09:15 AM PKT';
    }

    return { isOpen, timeStr, note };
}

function buildModernAppShell() {
    if (!document.body.classList.contains('dashboard-body')) return;
    if (document.querySelector('.psx-status-ribbon')) return;

    const mainWrapper = document.querySelector('.main-wrapper');
    const oldTopNav = document.querySelector('.top-nav');
    if (!mainWrapper || !oldTopNav) return;

    const page = getCurrentPageName();
    const primaryLinks = [
        { href: 'dashboard.html', icon: 'fa-chart-pie', label: 'Dashboard', simpleLabel: 'Home', match: ['dashboard.html'] },
        { href: 'screener-demo.html', icon: 'fa-sliders', label: 'AI Screener', simpleLabel: 'Find Stocks', match: ['screener-demo.html', 'screener.html'] },
        { href: 'market-overview.html', icon: 'fa-globe', label: 'Market Overview', simpleLabel: 'Market Overview', match: ['market-overview.html'] },
        { href: 'portfolio.html', icon: 'fa-briefcase', label: 'Portfolio', simpleLabel: 'My Portfolio', match: ['portfolio.html', 'watchlist.html'] },
        { href: 'news.html', icon: 'fa-newspaper', label: 'News', simpleLabel: 'News', match: ['news.html'] },
    ];
    const moreLinks = [
        { href: 'forecasting-lab.html', icon: 'fa-chart-line', label: 'Forecasting', simpleLabel: 'Stock Checkup' },
        { href: 'pattern-terminal.html', icon: 'fa-wand-magic-sparkles', label: 'Pattern Terminal', advOnly: true },
        { href: 'all-stocks.html', icon: 'fa-layer-group', label: 'All PSX Stocks', simpleLabel: 'Browse All Companies' },
        { href: 'track-record.html', icon: 'fa-tachometer-alt', label: 'System Accuracy', simpleLabel: 'Our Track Record' },
        { href: 'calibration.html', icon: 'fa-bullseye', label: 'Confidence Calibration', advOnly: true },
        { href: 'watchlist.html', icon: 'fa-star', label: 'Watchlist', simpleLabel: 'Saved Stocks' },
        { href: 'compare.html', icon: 'fa-code-compare', label: 'Compare Stocks', advOnly: true },
        { href: 'how-it-works.html', icon: 'fa-circle-info', label: 'How It Works', simpleLabel: 'How InvestOPak Works' },
        { href: 'glossary.html', icon: 'fa-book-open', label: 'Glossary', simpleLabel: 'Stock Words Explained', simpleOnly: true },
        { href: 'settings.html', icon: 'fa-cog', label: 'Settings', simpleLabel: 'Settings' },
    ];

    const isMoreActive = moreLinks.some((m) => m.href === page);

    // 1. Slim PSX Market Status Ribbon
    const ribbon = document.createElement('div');
    ribbon.className = 'psx-status-ribbon';
    ribbon.innerHTML =
        '<div class="psx-status-ribbon-inner">' +
        '  <div class="psx-ribbon-group">' +
        '    <span class="psx-ribbon-pill"><span id="psx-ribbon-dot" class="psx-status-dot closed"></span><span id="psx-ribbon-status">Market Closed</span></span>' +
        '    <span id="psx-ribbon-clock" style="font-weight:600;color:var(--text-primary);font-variant-numeric:tabular-nums;">--:--:-- PKT</span>' +
        '    <span class="psx-ribbon-sep">|</span>' +
        '    <span id="psx-ribbon-note">Checking PSX hours...</span>' +
        '  </div>' +
        '  <div class="psx-ribbon-group">' +
        '    <span>PSX Continuous Market</span>' +
        '    <span class="psx-ribbon-sep">|</span>' +
        '    <span class="psx-ribbon-pill" style="color:var(--accent-color);border-color:var(--accent-border);background:var(--accent-light);"><span class="psx-status-dot live"></span>Live PSX Feed</span>' +
        '  </div>' +
        '</div>';
    mainWrapper.insertBefore(ribbon, oldTopNav);

    function tickRibbon() {
        const st = getPsxMarketState();
        const dot = document.getElementById('psx-ribbon-dot');
        const statusEl = document.getElementById('psx-ribbon-status');
        const clockEl = document.getElementById('psx-ribbon-clock');
        const noteEl = document.getElementById('psx-ribbon-note');
        if (dot) dot.className = 'psx-status-dot ' + (st.isOpen ? 'open' : 'closed');
        if (statusEl) statusEl.textContent = st.isOpen ? 'Market Open' : 'Market Closed';
        if (clockEl) clockEl.textContent = st.timeStr;
        if (noteEl) noteEl.textContent = st.note;
    }
    tickRibbon();
    setInterval(tickRibbon, 1000);

    // 2. Rebuild .top-nav into Floating Pill Navigation
    const navLinksHtml = primaryLinks.map((item) => {
        const active = item.match.includes(page) ? ' active' : '';
        const lbl = item.simpleLabel
            ? `<span class="adv-only">${item.label}</span><span class="simple-only">${item.simpleLabel}</span>`
            : `<span>${item.label}</span>`;
        return `<a href="${item.href}" class="psx-pill-link${active}"><i class="fas ${item.icon}"></i>${lbl}</a>`;
    }).join('');

    const moreLinksHtml = moreLinks.map((item) => {
        const classes = [];
        if (item.href === page) classes.push('active');
        if (item.advOnly) classes.push('adv-only');
        if (item.simpleOnly) classes.push('simple-only');
        const clsAttr = classes.length ? ` class="${classes.join(' ')}"` : '';
        const lbl = item.simpleLabel && item.simpleLabel !== item.label
            ? `<span class="adv-only">${item.label}</span><span class="simple-only">${item.simpleLabel}</span>`
            : `<span>${item.label}</span>`;
        return `<a href="${item.href}"${clsAttr}><i class="fas ${item.icon}"></i>${lbl}</a>`;
    }).join('');

    oldTopNav.innerHTML =
        '<div class="psx-topnav-inner">' +
        '  <div class="psx-brand-wrap">' +
        '    <a href="index.html" class="psx-brand-link">' +
        '      <span class="psx-brand-logo-img" aria-hidden="true"></span>' +
        '      <span>Invest<span style="color:var(--accent-color);">OPak</span></span>' +
        '      <span class="psx-brand-badge">+AI</span>' +
        '    </a>' +
        '    <div class="psx-global-search">' +
        '      <i class="fas fa-search"></i>' +
        '      <input type="text" id="psx-global-search-input" placeholder="Search PSX..." autocomplete="off" aria-label="Search PSX stocks" />' +
        '      <span class="psx-kbd">Ctrl K</span>' +
        '      <div id="psx-global-search-dropdown" class="psx-search-dropdown"></div>' +
        '    </div>' +
        '  </div>' +
        '  <nav class="psx-pill-nav" aria-label="Primary Navigation">' +
             navLinksHtml +
        '    <div class="psx-more-wrap">' +
        `      <button type="button" id="psx-more-btn" class="psx-pill-link${isMoreActive ? ' active' : ''}"><span>More</span><i class="fas fa-chevron-down" style="font-size:0.68rem;"></i></button>` +
        '      <div id="psx-more-menu" class="psx-more-menu">' + moreLinksHtml + '</div>' +
        '    </div>' +
        '  </nav>' +
        '  <div class="psx-nav-right">' +
        `    <a href="settings.html" id="psx-currency-pill" class="psx-simple-pill" style="display:${getInvestOPakCurrency() === 'USD' ? 'inline-flex' : 'none'};" title="Reporting in USD (1 USD = ${getUsdPkrRate().toFixed(2)} PKR) — click to switch back to PKR in Settings"><i class="fas fa-dollar-sign"></i> USD</a>` +
        '    <a href="settings.html" class="psx-simple-pill simple-only" title="Simple Mode is active — click to switch back to Advanced in Settings"><i class="fas fa-wand-magic-sparkles"></i> Simple Mode</a>' +
        '    <button type="button" id="theme-toggle" class="psx-icon-circle" aria-label="Toggle Theme" title="Toggle Theme"><i class="fas fa-moon"></i></button>' +
        '    <a href="settings.html" class="psx-icon-circle" title="Settings" aria-label="Settings"><i class="fas fa-cog"></i></a>' +
        '    <a class="user-profile" href="profile.html">' +
        '      <div class="avatar">G</div>' +
        '      <span>Guest</span>' +
        '      <i class="fas fa-chevron-down" style="font-size:0.65rem;color:var(--text-muted);"></i>' +
        '    </a>' +
        '  </div>' +
        '</div>';

    // 3. Dismissible Research & Diagnostic Notice Ribbon
    let dismissed = false;
    try { dismissed = sessionStorage.getItem('investopak_notice_dismissed') === '1'; } catch (_) {}
    if (dismissed) {
        document.body.classList.add('psx-notice-hidden');
    } else {
        const notice = document.createElement('div');
        notice.className = 'psx-notice-bar';
        notice.id = 'psx-notice-bar';
        notice.innerHTML =
            '<div class="psx-notice-inner">' +
            '  <div class="psx-notice-text">' +
            '    <i class="fas fa-circle-info"></i>' +
            '    <span class="adv-only"><strong>Research &amp; Diagnostic Notice:</strong> Indicators, pattern detections, calibrated forecasts, and conflict checks are quantitative decision-support tools — never guaranteed buy/sell signals or financial advice.</span>' +
            '    <span class="simple-only"><strong>Beginner Note:</strong> InvestOPak helps you understand Pakistan Stock Exchange companies using real market data — always learn before investing real money.</span>' +
            '  </div>' +
            '  <button type="button" class="psx-notice-close" id="psx-notice-close" aria-label="Dismiss notice"><i class="fas fa-times"></i></button>' +
            '</div>';
        oldTopNav.insertAdjacentElement('afterend', notice);
        const closeBtn = document.getElementById('psx-notice-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', () => {
                notice.remove();
                document.body.classList.add('psx-notice-hidden');
                try { sessionStorage.setItem('investopak_notice_dismissed', '1'); } catch (_) {}
                window.dispatchEvent(new Event('resize'));
            });
        }
    }

    // 4. More Dropdown Logic
    const moreBtn = document.getElementById('psx-more-btn');
    const moreMenu = document.getElementById('psx-more-menu');
    if (moreBtn && moreMenu) {
        moreBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            moreMenu.classList.toggle('open');
        });
        document.addEventListener('click', () => moreMenu.classList.remove('open'));
    }

    // 5. Global Ctrl+K Stock Search (live /api/stocks -> {tickers: [...]} + company names)
    const PSX_COMPANY_META = {
        OGDC: { name: 'Oil & Gas Development Co.', sector: 'Oil & Gas Exploration' },
        PPL: { name: 'Pakistan Petroleum Limited', sector: 'Oil & Gas Exploration' },
        MARI: { name: 'Mari Energies Limited', sector: 'Oil & Gas Exploration' },
        POL: { name: 'Pakistan Oilfields Limited', sector: 'Oil & Gas Exploration' },
        PSO: { name: 'Pakistan State Oil', sector: 'Oil & Gas Marketing' },
        SNGP: { name: 'Sui Northern Gas Pipelines', sector: 'Oil & Gas Marketing' },
        SSGC: { name: 'Sui Southern Gas Company', sector: 'Oil & Gas Marketing' },
        MEBL: { name: 'Meezan Bank Limited', sector: 'Commercial Banks' },
        HBL: { name: 'Habib Bank Limited', sector: 'Commercial Banks' },
        UBL: { name: 'United Bank Limited', sector: 'Commercial Banks' },
        MCB: { name: 'MCB Bank Limited', sector: 'Commercial Banks' },
        NBP: { name: 'National Bank of Pakistan', sector: 'Commercial Banks' },
        BAHL: { name: 'Bank AL Habib Limited', sector: 'Commercial Banks' },
        BAFL: { name: 'Bank Alfalah Limited', sector: 'Commercial Banks' },
        ABL: { name: 'Allied Bank Limited', sector: 'Commercial Banks' },
        FABL: { name: 'Faysal Bank Limited', sector: 'Commercial Banks' },
        BOP: { name: 'The Bank of Punjab', sector: 'Commercial Banks' },
        SYS: { name: 'Systems Limited', sector: 'Technology & Communication' },
        TRG: { name: 'TRG Pakistan Limited', sector: 'Technology & Communication' },
        PTC: { name: 'Pakistan Telecommunication Co.', sector: 'Technology & Communication' },
        AVN: { name: 'Avanceon Limited', sector: 'Technology & Communication' },
        LUCK: { name: 'Lucky Cement Limited', sector: 'Cement' },
        DGKC: { name: 'D.G. Khan Cement', sector: 'Cement' },
        MLCF: { name: 'Maple Leaf Cement', sector: 'Cement' },
        FCCL: { name: 'Fauji Cement Company', sector: 'Cement' },
        CHCC: { name: 'Cherat Cement Company', sector: 'Cement' },
        PIOC: { name: 'Pioneer Cement Limited', sector: 'Cement' },
        KOHC: { name: 'Kohat Cement Company', sector: 'Cement' },
        ENGROH: { name: 'Engro Holdings Limited (ENGRO)', sector: 'Inv. Banks / Conglomerate' },
        ENGRO: { name: 'Engro Holdings Limited (ENGROH)', sector: 'Inv. Banks / Conglomerate' },
        EFERT: { name: 'Engro Fertilizers Limited', sector: 'Fertilizer' },
        EPCL: { name: 'Engro Polymer & Chemicals', sector: 'Chemical' },
        EPQL: { name: 'Engro Powergen Qadirpur', sector: 'Power Generation' },
        FFC: { name: 'Fauji Fertilizer Company', sector: 'Fertilizer' },
        FATIMA: { name: 'Fatima Fertilizer Company', sector: 'Fertilizer' },
        HUBC: { name: 'The Hub Power Company', sector: 'Power Generation' },
        KEL: { name: 'K-Electric Limited', sector: 'Power Generation' },
        KAPCO: { name: 'Kot Addu Power Company', sector: 'Power Generation' },
        SEARL: { name: 'The Searle Company Limited', sector: 'Pharmaceuticals' },
        GLAXO: { name: 'GlaxoSmithKline Pakistan', sector: 'Pharmaceuticals' },
        HINOON: { name: 'Highnoon Laboratories', sector: 'Pharmaceuticals' },
        NESTLE: { name: 'Nestle Pakistan Limited', sector: 'Food & Personal Care' },
        COLG: { name: 'Colgate-Palmolive Pakistan', sector: 'Food & Personal Care' },
        UNITY: { name: 'Unity Foods Limited', sector: 'Food & Personal Care' },
        INDU: { name: 'Indus Motor Company', sector: 'Automobile Assembler' },
        HCAR: { name: 'Honda Atlas Cars Pakistan', sector: 'Automobile Assembler' },
        SAZEW: { name: 'Sazgar Engineering Works', sector: 'Automobile Assembler' },
        MTL: { name: 'Millat Tractors Limited', sector: 'Automobile Assembler' },
        ILP: { name: 'Interloop Limited', sector: 'Textile Composite' },
        NML: { name: 'Nishat Mills Limited', sector: 'Textile Composite' },
        PAEL: { name: 'Pak Elektron Limited', sector: 'Cable & Electrical Goods' },
        AIRLINK: { name: 'Air Link Communication', sector: 'Technology & Communication' },
    };

    let cachedStocks = null;

    async function ensureStocksLoaded() {
        if (cachedStocks && cachedStocks.length > 0) return cachedStocks;
        const apiBase = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';
        try {
            const res = await fetch(`${apiBase}/api/stocks`);
            if (res.ok) {
                const data = await res.json();
                const rawList = Array.isArray(data)
                    ? data
                    : (Array.isArray(data.tickers) ? data.tickers : (Array.isArray(data.stocks) ? data.stocks : []));

                const seen = new Set();
                const parsed = [];
                rawList.forEach((item) => {
                    const sym = typeof item === 'string'
                        ? item.trim().toUpperCase()
                        : String(item.symbol || item.ticker || '').trim().toUpperCase();
                    if (!sym || seen.has(sym) || sym === 'KSE100' || sym === 'PSX') return;
                    seen.add(sym);
                    const meta = PSX_COMPANY_META[sym] || {};
                    parsed.push({
                        symbol: sym,
                        name: (typeof item === 'object' && (item.name || item.company_name)) || meta.name || `${sym} (PSX Listed Equity)`,
                        sector: (typeof item === 'object' && item.sector) || meta.sector || 'PSX Equity',
                    });
                });

                if (parsed.length > 0) {
                    cachedStocks = parsed;
                    return cachedStocks;
                }
            }
        } catch (_) {}

        cachedStocks = Object.keys(PSX_COMPANY_META).map((sym) => ({
            symbol: sym,
            name: PSX_COMPANY_META[sym].name,
            sector: PSX_COMPANY_META[sym].sector,
        }));
        return cachedStocks;
    }

    function attachPsxStockSearch(inputEl, dropdownEl, opts) {
        if (!inputEl || !dropdownEl) return;
        const targetPage = (opts && opts.targetPage) || 'stock-details.html';

        function renderResults(query) {
            const q = (query || '').trim().toUpperCase();
            const pool = cachedStocks || [];
            let matches;
            if (!q) {
                const featured = ['OGDC', 'MEBL', 'SYS', 'LUCK', 'ENGROH', 'HBL', 'PSO', 'HUBC'];
                matches = featured
                    .map((sym) => pool.find((s) => s.symbol === sym))
                    .filter(Boolean);
                if (!matches.length) matches = pool.slice(0, 8);
            } else {
                const scored = [];
                for (let i = 0; i < pool.length; i++) {
                    const s = pool[i];
                    const sym = s.symbol;
                    const nm = (s.name || '').toUpperCase();
                    const sec = (s.sector || '').toUpperCase();
                    let score = 0;
                    if (sym === q) score = 100;
                    else if (sym.startsWith(q)) score = 80;
                    else if (sym.includes(q)) score = 60;
                    else if (nm.includes(q)) score = 45;
                    else if (sec.includes(q)) score = 25;
                    if (score > 0) scored.push({ s, score });
                }
                scored.sort((a, b) => b.score - a.score || a.s.symbol.localeCompare(b.s.symbol));
                matches = scored.slice(0, 10).map((x) => x.s);
            }

            if (!matches.length) {
                dropdownEl.innerHTML = '<div style="padding:0.65rem 0.75rem;font-size:0.8rem;color:var(--text-muted);">No matching PSX ticker found.</div>';
            } else {
                dropdownEl.innerHTML = matches.map((s) =>
                    `<a class="psx-search-item" href="${targetPage}?ticker=${encodeURIComponent(s.symbol)}">` +
                    `  <div style="min-width:0;"><strong style="color:var(--text-primary);">${s.symbol}</strong><div style="font-size:0.72rem;color:var(--text-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:205px;">${s.name}</div></div>` +
                    `  <span style="font-size:0.7rem;color:var(--accent-color);font-weight:600;flex-shrink:0;">Open &rarr;</span>` +
                    `</a>`
                ).join('');
            }
            dropdownEl.classList.add('open');
        }

        inputEl.addEventListener('focus', async () => {
            await ensureStocksLoaded();
            renderResults(inputEl.value);
        });
        inputEl.addEventListener('input', async () => {
            await ensureStocksLoaded();
            renderResults(inputEl.value);
        });
        inputEl.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                const first = dropdownEl.querySelector('.psx-search-item');
                if (first) {
                    e.preventDefault();
                    window.location.href = first.getAttribute('href');
                } else if (inputEl.value.trim()) {
                    e.preventDefault();
                    const sym = inputEl.value.trim().toUpperCase().replace(/[^A-Z0-9.\-]/g, '');
                    if (sym) window.location.href = `${targetPage}?ticker=${encodeURIComponent(sym)}`;
                }
            } else if (e.key === 'Escape') {
                dropdownEl.classList.remove('open');
                inputEl.blur();
            }
        });
        document.addEventListener('click', (e) => {
            if (!inputEl.contains(e.target) && !dropdownEl.contains(e.target)) {
                dropdownEl.classList.remove('open');
            }
        });
    }

    window.attachPsxStockSearch = attachPsxStockSearch;

    const searchInput = document.getElementById('psx-global-search-input');
    const searchDrop = document.getElementById('psx-global-search-dropdown');
    if (searchInput && searchDrop) {
        attachPsxStockSearch(searchInput, searchDrop, { targetPage: 'stock-details.html' });
        document.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
                e.preventDefault();
                searchInput.focus();
                searchInput.select();
            }
        });
    }

    // Also auto-wire stock-details.html top quick-switch bar if present
    const quickSwitch = document.getElementById('stock-quick-switch');
    const quickDrop = document.getElementById('stock-quick-switch-dropdown');
    if (quickSwitch && quickDrop) {
        attachPsxStockSearch(quickSwitch, quickDrop, { targetPage: 'stock-details.html' });
    }
}

document.addEventListener('DOMContentLoaded', () => {
    // 1. Upgrade app pages to modern Warm-Emerald topbar shell
    buildModernAppShell();

    // 2. Theme Toggle (works on both landing/auth pages and app pages)
    const themeToggle = document.getElementById('theme-toggle');
    if (themeToggle) {
        const icon = themeToggle.querySelector('i');
        const savedTheme = localStorage.getItem('theme');

        function updateIcon(isDark) {
            if (!icon) return;
            if (isDark) {
                icon.classList.remove('fa-moon');
                icon.classList.add('fa-sun');
            } else {
                icon.classList.remove('fa-sun');
                icon.classList.add('fa-moon');
            }
        }

        if (savedTheme === 'dark') {
            document.documentElement.setAttribute('data-theme', 'dark');
            updateIcon(true);
        } else {
            document.documentElement.setAttribute('data-theme', 'light');
            updateIcon(false);
        }

        themeToggle.addEventListener('click', () => {
            const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
            if (isDark) {
                document.documentElement.setAttribute('data-theme', 'light');
                localStorage.setItem('theme', 'light');
                updateIcon(false);
            } else {
                document.documentElement.setAttribute('data-theme', 'dark');
                localStorage.setItem('theme', 'dark');
                updateIcon(true);
            }
        });
    }

    // 3. FAQ Accordion Logic
    const faqItems = document.querySelectorAll('.faq-item');
    faqItems.forEach((item) => {
        const question = item.querySelector('.faq-question');
        if (question) {
            question.addEventListener('click', () => {
                faqItems.forEach((otherItem) => {
                    if (otherItem !== item) {
                        otherItem.classList.remove('active');
                        const oIcon = otherItem.querySelector('i');
                        if (oIcon) oIcon.classList.replace('fa-minus', 'fa-plus');
                    }
                });
                item.classList.toggle('active');
                const iIcon = item.querySelector('i');
                if (iIcon) {
                    if (item.classList.contains('active')) {
                        iIcon.classList.replace('fa-plus', 'fa-minus');
                    } else {
                        iIcon.classList.replace('fa-minus', 'fa-plus');
                    }
                }
            });
        }
    });

    // 4. Guest-friendly Navbar, Profile & Settings Authentication Hydration (/api/auth/me)
    if (!window.__investopakAuthHydrated) {
        window.__investopakAuthHydrated = true;

        function renderAuthUI(user) {
            const existingNavAuth = document.querySelector('.top-nav .user-profile, .top-nav .nav-auth-guest, .top-nav .nav-auth-user');
            if (existingNavAuth) {
                if (!user) {
                    const guestWrap = document.createElement('div');
                    guestWrap.className = 'nav-auth-guest';
                    guestWrap.style.cssText = 'display:inline-flex;align-items:center;gap:0.45rem;';
                    guestWrap.innerHTML =
                        '<a href="login.html" class="btn btn-outline" style="padding:0.42rem 0.9rem;font-size:0.8rem;border-radius:999px;text-decoration:none;">Sign In</a>' +
                        '<a href="signup.html" class="btn btn-primary" style="padding:0.42rem 0.95rem;font-size:0.8rem;border-radius:999px;text-decoration:none;">Get Started</a>';
                    existingNavAuth.replaceWith(guestWrap);
                } else {
                    const wrapper = document.createElement('div');
                    wrapper.className = 'nav-auth-user';
                    wrapper.style.cssText = 'position:relative;display:inline-flex;align-items:center;';

                    const trigger = document.createElement('button');
                    trigger.type = 'button';
                    trigger.className = 'user-profile';
                    trigger.style.cssText = 'background:var(--bg-secondary);border:1px solid var(--border-color);border-radius:999px;cursor:pointer;padding:0.24rem 0.72rem 0.24rem 0.28rem;display:inline-flex;align-items:center;gap:0.48rem;color:var(--text-primary);font:inherit;font-size:0.82rem;font-weight:600;';

                    const av = document.createElement('div');
                    av.className = 'avatar';
                    av.textContent = user.initials || 'IN';

                    const nameSpan = document.createElement('span');
                    nameSpan.textContent = user.full_name || user.email;

                    const chev = document.createElement('i');
                    chev.className = 'fas fa-chevron-down';
                    chev.style.cssText = 'font-size:0.65rem;color:var(--text-muted);';

                    trigger.appendChild(av);
                    trigger.appendChild(nameSpan);
                    trigger.appendChild(chev);

                    const menu = document.createElement('div');
                    menu.style.cssText =
                        'display:none;position:absolute;top:calc(100% + 8px);right:0;min-width:225px;' +
                        'background:var(--bg-secondary);border:1px solid var(--border-color);border-radius:14px;' +
                        'box-shadow:var(--shadow-lg);padding:0.5rem;z-index:1600;';

                    const headerDiv = document.createElement('div');
                    headerDiv.style.cssText = 'padding:0.45rem 0.6rem 0.6rem;border-bottom:1px solid var(--border-color);margin-bottom:0.35rem;';
                    const hName = document.createElement('div');
                    hName.style.cssText = 'font-size:0.84rem;font-weight:700;color:var(--text-primary);';
                    hName.textContent = user.full_name || 'Investor';
                    const hEmail = document.createElement('div');
                    hEmail.style.cssText = 'font-size:0.72rem;color:var(--text-muted);word-break:break-all;';
                    hEmail.textContent = user.email || '';
                    headerDiv.appendChild(hName);
                    headerDiv.appendChild(hEmail);

                    const profLink = document.createElement('a');
                    profLink.href = 'profile.html';
                    profLink.style.cssText = 'display:flex;align-items:center;gap:0.5rem;padding:0.48rem 0.6rem;border-radius:8px;font-size:0.82rem;color:var(--text-primary);text-decoration:none;font-weight:500;';
                    profLink.innerHTML = '<i class="fas fa-user-circle" style="color:var(--accent-color);"></i> My Profile';

                    const logoutBtn = document.createElement('button');
                    logoutBtn.type = 'button';
                    logoutBtn.style.cssText = 'width:100%;display:flex;align-items:center;gap:0.5rem;padding:0.48rem 0.6rem;border-radius:8px;font-size:0.82rem;color:#dc2626;background:transparent;border:none;cursor:pointer;text-align:left;font-weight:600;';
                    logoutBtn.innerHTML = '<i class="fas fa-right-from-bracket"></i> Sign Out';
                    logoutBtn.addEventListener('click', async () => {
                        try {
                            await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
                        } catch (_) {}
                        try { sessionStorage.removeItem('investopak_auth_user'); } catch (_) {}
                        window.location.reload();
                    });

                    menu.appendChild(headerDiv);
                    menu.appendChild(profLink);
                    menu.appendChild(logoutBtn);

                    trigger.addEventListener('click', (ev) => {
                        ev.stopPropagation();
                        menu.style.display = menu.style.display === 'block' ? 'none' : 'block';
                    });
                    document.addEventListener('click', () => {
                        menu.style.display = 'none';
                    });

                    wrapper.appendChild(trigger);
                    wrapper.appendChild(menu);
                    existingNavAuth.replaceWith(wrapper);
                }
            }

            // Hydrate profile.html if present
            const profAvatar = document.getElementById('profile-avatar');
            const profName = document.getElementById('profile-name');
            const profEmail = document.getElementById('profile-email');
            const profBadge = document.getElementById('profile-badge');
            const profActions = document.getElementById('profile-actions');
            if (profName && profEmail) {
                if (user) {
                    if (profAvatar) profAvatar.textContent = user.initials || 'IN';
                    profName.textContent = user.full_name || 'Investor';
                    profEmail.textContent = user.email || '';
                    if (profBadge) profBadge.textContent = user.investor_profile || 'Retail Investor';
                    if (profActions) {
                        profActions.innerHTML =
                            '<button type="button" id="profile-signout-btn" class="btn btn-secondary btn-sm">' +
                            '<i class="fas fa-arrow-right-from-bracket"></i> Sign Out</button>';
                        const signOutBtn = document.getElementById('profile-signout-btn');
                        if (signOutBtn) {
                            signOutBtn.addEventListener('click', async () => {
                                try {
                                    await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
                                } catch (_) {}
                                try { sessionStorage.removeItem('investopak_auth_user'); } catch (_) {}
                                window.location.href = 'login.html';
                            });
                        }
                    }
                } else {
                    if (profAvatar) profAvatar.textContent = 'G';
                    profName.textContent = 'Guest Investor';
                    profEmail.textContent = 'Sign in or create an account to save your profile and preferences.';
                    if (profBadge) profBadge.textContent = 'Guest Session';
                    if (profActions) {
                        profActions.innerHTML =
                            '<a href="login.html" class="btn btn-primary btn-sm" style="margin-right:0.5rem;">Sign In</a>' +
                            '<a href="signup.html" class="btn btn-secondary btn-sm">Create Account</a>';
                    }
                }
            }

            // Hydrate settings.html account fields if present
            const setName = document.getElementById('settings-account-name');
            const setEmail = document.getElementById('settings-account-email');
            if (setName && setEmail) {
                setName.value = user ? (user.full_name || '') : 'Guest Session';
                setEmail.value = user ? (user.email || '') : 'Not signed in';
            }
        }

        // Fast paint from sessionStorage if available, then verify authoritative session with /api/auth/me
        try {
            const cached = sessionStorage.getItem('investopak_auth_user');
            if (cached) {
                const parsed = JSON.parse(cached);
                if (parsed && parsed.email) renderAuthUI(parsed);
            }
        } catch (_) {}

        (async function hydrateAuthFromServer() {
            let user = null;
            try {
                const res = await fetch('/api/auth/me', {
                    method: 'GET',
                    credentials: 'same-origin',
                    cache: 'no-store',
                    headers: { 'Accept': 'application/json' },
                });
                if (res.ok) {
                    const data = await res.json();
                    if (data && data.authenticated && data.user) {
                        user = data.user;
                    }
                }
            } catch (_) {}

            try {
                if (user) sessionStorage.setItem('investopak_auth_user', JSON.stringify(user));
                else sessionStorage.removeItem('investopak_auth_user');
            } catch (_) {}

            renderAuthUI(user);
        })();
    }

    // =========================================================================
    // SIMPLE MODE INTERACTIVE 4-STEP WELCOME TUTORIAL
    // Explains the InvestOPak system in plain English when Simple Mode is active
    // =========================================================================
    function wrapTourDemo(clipLabel, stageHtml) {
        return (
            '<div class="tour-demo-player">' +
            '  <div class="tour-demo-chrome">' +
            '    <div class="tour-demo-dots"><span></span><span></span><span></span></div>' +
            '    <span class="tour-demo-live-tag"><span class="tour-demo-live-dot"></span> ' + clipLabel + '</span>' +
            '    <span style="width:36px;" aria-hidden="true"></span>' +
            '  </div>' +
            '  <div class="tour-demo-stage">' + stageHtml + '</div>' +
            '  <div class="tour-demo-progress"><div class="tour-demo-progress-fill"></div></div>' +
            '</div>'
        );
    }

    const SIMPLE_TOUR_KEY = 'investopak_simple_tour_seen';
    const SIMPLE_TOUR_SLIDES = [
        {
            badge: 'Step 1 of 4 · Welcome',
            icon: 'fa-wand-magic-sparkles',
            title: 'Welcome to InvestOPak',
            lead: 'New to the Pakistan Stock Exchange (PSX)? You do not need a finance background. InvestOPak reads daily prices, real company financial reports, and Pakistani business news — then turns them into a clear summary.',
            bodyHtml:
                wrapTourDemo('PREVIEW · HOW INVESTOPAK WORKS',
                    '<div class="tour-s1">' +
                    '  <div class="tour-s1-inputs">' +
                    '    <div class="tour-s1-pill"><i class="fas fa-chart-line"></i> Daily PSX Prices</div>' +
                    '    <div class="tour-s1-pill"><i class="fas fa-building-columns"></i> Company Profits</div>' +
                    '    <div class="tour-s1-pill"><i class="fas fa-newspaper"></i> Pakistan News</div>' +
                    '  </div>' +
                    '  <div class="tour-s1-track"><span class="tour-s1-packet"></span><span class="tour-s1-packet delay"></span></div>' +
                    '  <div class="tour-s1-hub"><i class="fas fa-microchip"></i><strong>InvestOPak AI</strong><span>4 Safety Checks</span></div>' +
                    '  <div class="tour-s1-track"><span class="tour-s1-packet"></span></div>' +
                    '  <div class="tour-s1-verdict">' +
                    '    <span class="tour-s1-vbadge">Clear Verdict</span>' +
                    '    <strong>Buy · Wait · Avoid</strong>' +
                    '    <span>Plain English</span>' +
                    '  </div>' +
                    '</div>'
                ) +
                '<div class="simple-tour-tip"><i class="fas fa-shield-halved"></i><span><strong>Built for clarity:</strong> Complex trading charts and financial jargon stay out of your way. You can always enable deeper technical tools anytime in Settings.</span></div>'
        },
        {
            badge: 'Step 2 of 4 · Start Here',
            icon: 'fa-compass',
            title: 'First Check Market Mood, Then Pick a Company',
            lead: 'On your Home screen, check whether the overall PSX market (KSE-100) is rising or calm today — then click Check Stock on any Top 10 company or use Find Stocks.',
            bodyHtml:
                wrapTourDemo('PREVIEW · HOME SCREEN FLOW',
                    '<div class="tour-s2">' +
                    '  <div class="tour-s2-panel">' +
                    '    <div class="tour-s2-head"><span>Market Mood</span><span class="badge bullish-badge" style="font-size:0.62rem;padding:1px 6px;">Rising</span></div>' +
                    '    <svg viewBox="0 0 180 54" width="100%" height="54" style="display:block;overflow:visible;">' +
                    '      <path class="tour-s2-line" d="M4,46 L28,40 L52,43 L78,30 L106,33 L134,18 L156,21 L176,8" fill="none" stroke="#1b6b52" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>' +
                    '    </svg>' +
                    '    <div style="font-size:0.65rem;color:var(--text-secondary);">KSE-100 · Last 30 days</div>' +
                    '  </div>' +
                    '  <div class="tour-s2-panel">' +
                    '    <div class="tour-s2-head"><span>Top Stocks Today</span><span style="font-size:0.63rem;color:var(--accent-color);">PSX Live</span></div>' +
                    '    <div class="tour-s2-row target"><strong>1. OGDC</strong><span style="color:#15803d;font-weight:700;">Looking Up</span><span class="tour-s2-btn">Check Stock &rarr;</span></div>' +
                    '    <div class="tour-s2-row"><strong>2. LUCK</strong><span style="color:#15803d;font-weight:700;">Looking Up</span><span class="tour-s2-btn">Check Stock &rarr;</span></div>' +
                    '    <div class="tour-s2-row"><strong>3. MCB</strong><span style="color:#b45309;font-weight:700;">Calm</span><span class="tour-s2-btn">Check Stock &rarr;</span></div>' +
                    '  </div>' +
                    '  <i class="fas fa-arrow-pointer tour-s2-cursor" aria-hidden="true"></i>' +
                    '</div>'
                ) +
                '<div class="simple-tour-tip"><i class="fas fa-magnifying-glass"></i><span><strong>Tip:</strong> You can also type any PSX company name in the top search bar, or open <strong>Find Stocks</strong> to answer quick goal questions.</span></div>'
        },
        {
            badge: 'Step 3 of 4 · Our 4 Checks',
            icon: 'fa-microscope',
            title: 'How Stock Checkup Inspects Every Company',
            lead: 'Instead of guessing from one chart, Stock Checkup runs 4 independent checks on every company — price trend, real profits, price bumpiness, and Pakistan business news.',
            bodyHtml:
                wrapTourDemo('PREVIEW · LIVE 4-CHECK SCANNER',
                    '<div class="tour-s3">' +
                    '  <div class="tour-s3-beam"></div>' +
                    '  <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.71rem;font-weight:800;color:var(--text-primary);padding-bottom:0.2rem;border-bottom:1px solid var(--border-subtle);">' +
                    '    <span><i class="fas fa-building" style="color:var(--accent-color);margin-right:5px;"></i> OGDC · Oil &amp; Gas Dev</span>' +
                    '    <span style="color:var(--accent-color);">Running 4 Checks...</span>' +
                    '  </div>' +
                    '  <div class="tour-s3-item"><span class="tour-s3-lbl"><i class="fas fa-arrow-trend-up"></i> 1–2 Week Trend</span><div class="tour-s3-track"><div class="tour-s3-fill f1"></div></div><span class="tour-s3-val" style="color:#15803d;">Looking Up</span></div>' +
                    '  <div class="tour-s3-item"><span class="tour-s3-lbl"><i class="fas fa-heart-pulse"></i> Company Health</span><div class="tour-s3-track"><div class="tour-s3-fill f2"></div></div><span class="tour-s3-val" style="color:#15803d;">Strong 84/100</span></div>' +
                    '  <div class="tour-s3-item"><span class="tour-s3-lbl"><i class="fas fa-wave-square"></i> Price Swings</span><div class="tour-s3-track"><div class="tour-s3-fill f3"></div></div><span class="tour-s3-val" style="color:#b45309;">Moderate</span></div>' +
                    '  <div class="tour-s3-item"><span class="tour-s3-lbl"><i class="fas fa-newspaper"></i> Pakistan News</span><div class="tour-s3-track"><div class="tour-s3-fill f4"></div></div><span class="tour-s3-val" style="color:#15803d;">Positive</span></div>' +
                    '</div>'
                ) +
                '<div class="simple-tour-tip"><i class="fas fa-chart-area"></i><span><strong>Simple graphs only:</strong> Stock Checkup shows a clean 6-month closing price line and plain 1-week &amp; 2-week direction cards.</span></div>'
        },
        {
            badge: 'Step 4 of 4 · Honest Verdicts',
            icon: 'fa-circle-check',
            title: 'Clear Verdicts — And Why "Wait" Protects You',
            lead: 'Watch how InvestOPak reacts to different situations: when signals agree it highlights Favorable, and when signals clash it tells you to Wait instead of guessing.',
            bodyHtml:
                wrapTourDemo('PREVIEW · LIVE VERDICT SCENARIOS',
                    '<div class="tour-s4">' +
                    '  <div class="tour-s4-slide sc-buy">' +
                    '    <div style="font-size:0.72rem;font-weight:700;color:var(--text-secondary);">Scenario 1 · Signals Agree Positively</div>' +
                    '    <div class="tour-s4-chips"><span class="tour-s4-chip good"><i class="fas fa-check"></i> Trend Rising</span><span class="tour-s4-chip good"><i class="fas fa-check"></i> Strong Profits</span><span class="tour-s4-chip good"><i class="fas fa-check"></i> Positive News</span></div>' +
                    '    <div class="tour-s4-result"><span class="simple-verdict-pill buy" style="padding:0.25rem 0.75rem;font-size:0.8rem;"><i class="fas fa-circle-arrow-up"></i> Consider Buying</span><span style="font-size:0.72rem;color:var(--text-secondary);">Multiple checks point upward</span></div>' +
                    '  </div>' +
                    '  <div class="tour-s4-slide sc-wait">' +
                    '    <div style="font-size:0.72rem;font-weight:700;color:var(--text-secondary);">Scenario 2 · Mixed or Conflicting Signals</div>' +
                    '    <div class="tour-s4-chips"><span class="tour-s4-chip good"><i class="fas fa-check"></i> Trend Rising</span><span class="tour-s4-chip bad"><i class="fas fa-xmark"></i> High Debt</span><span class="tour-s4-chip warn"><i class="fas fa-exclamation"></i> Mixed News</span></div>' +
                    '    <div class="tour-s4-result"><span class="simple-verdict-pill wait" style="padding:0.25rem 0.75rem;font-size:0.8rem;"><i class="fas fa-pause-circle"></i> Wait / Hold Off</span><span style="font-size:0.72rem;color:var(--text-secondary);">Refuses to guess when unsure</span></div>' +
                    '  </div>' +
                    '  <div class="tour-s4-slide sc-avoid">' +
                    '    <div style="font-size:0.72rem;font-weight:700;color:var(--text-secondary);">Scenario 3 · Downward Pressure &amp; High Risk</div>' +
                    '    <div class="tour-s4-chips"><span class="tour-s4-chip bad"><i class="fas fa-xmark"></i> Trend Falling</span><span class="tour-s4-chip bad"><i class="fas fa-xmark"></i> Sharp Price Swings</span><span class="tour-s4-chip bad"><i class="fas fa-xmark"></i> Negative News</span></div>' +
                    '    <div class="tour-s4-result"><span class="simple-verdict-pill avoid" style="padding:0.25rem 0.75rem;font-size:0.8rem;"><i class="fas fa-triangle-exclamation"></i> Avoid / Stay Cautious</span><span style="font-size:0.72rem;color:var(--text-secondary);">Warns you away from risky setups</span></div>' +
                    '  </div>' +
                    '</div>'
                ) +
                '<div class="simple-tour-tip"><i class="fas fa-circle-info"></i><span><strong>Reminder:</strong> InvestOPak is an educational PSX research tool, not financial advice. Open <strong>Our Track Record</strong> anytime to see our real past accuracy.</span></div>'
        }
    ];

    function openSimpleTutorial(forceOpen) {
        const isSimple = document.documentElement.getAttribute('data-ui-mode') === 'simple';
        if (!forceOpen && !isSimple) return;
        if (!forceOpen) {
            try { if (localStorage.getItem(SIMPLE_TOUR_KEY) === '1') return; } catch (_) {}
        }

        const existing = document.getElementById('investopak-simple-tour');
        if (existing) existing.remove();

        let stepIdx = 0;

        const backdrop = document.createElement('div');
        backdrop.id = 'investopak-simple-tour';
        backdrop.className = 'simple-tour-backdrop';
        backdrop.setAttribute('role', 'dialog');
        backdrop.setAttribute('aria-modal', 'true');
        backdrop.setAttribute('aria-label', 'InvestOPak Simple Mode Tutorial');

        backdrop.innerHTML =
            '<div class="simple-tour-modal">' +
            '  <div class="simple-tour-header">' +
            '    <span class="simple-tour-step-pill" id="simple-tour-badge"></span>' +
            '    <button type="button" class="simple-tour-close" id="simple-tour-close" aria-label="Close tutorial"><i class="fas fa-xmark"></i></button>' +
            '  </div>' +
            '  <div class="simple-tour-body">' +
            '    <h2 class="simple-tour-title" id="simple-tour-title"></h2>' +
            '    <p class="simple-tour-lead" id="simple-tour-lead"></p>' +
            '    <div id="simple-tour-content"></div>' +
            '  </div>' +
            '  <div class="simple-tour-footer">' +
            '    <div class="simple-tour-dots" id="simple-tour-dots"></div>' +
            '    <div class="simple-tour-actions">' +
            '      <button type="button" class="btn btn-secondary btn-sm" id="simple-tour-prev">Back</button>' +
            '      <button type="button" class="btn btn-primary btn-sm" id="simple-tour-next">Next <i class="fas fa-arrow-right"></i></button>' +
            '    </div>' +
            '  </div>' +
            '</div>';

        document.body.appendChild(backdrop);

        const badgeEl = backdrop.querySelector('#simple-tour-badge');
        const titleEl = backdrop.querySelector('#simple-tour-title');
        const leadEl = backdrop.querySelector('#simple-tour-lead');
        const contentEl = backdrop.querySelector('#simple-tour-content');
        const dotsEl = backdrop.querySelector('#simple-tour-dots');
        const prevBtn = backdrop.querySelector('#simple-tour-prev');
        const nextBtn = backdrop.querySelector('#simple-tour-next');
        const closeBtn = backdrop.querySelector('#simple-tour-close');

        function closeTour(goToDashboard) {
            try { localStorage.setItem(SIMPLE_TOUR_KEY, '1'); } catch (_) {}
            document.removeEventListener('keydown', onKey);
            backdrop.remove();
            if (goToDashboard && getCurrentPageName() !== 'dashboard.html') {
                window.location.href = 'dashboard.html';
            }
        }

        function renderSlide() {
            const slide = SIMPLE_TOUR_SLIDES[stepIdx];
            badgeEl.innerHTML = '<i class="fas ' + slide.icon + '"></i> ' + slide.badge;
            titleEl.textContent = slide.title;
            leadEl.textContent = slide.lead;
            contentEl.innerHTML = slide.bodyHtml;

            dotsEl.innerHTML = SIMPLE_TOUR_SLIDES.map((_, i) =>
                '<button type="button" class="simple-tour-dot' + (i === stepIdx ? ' active' : '') + '" data-idx="' + i + '" aria-label="Go to step ' + (i + 1) + '"></button>'
            ).join('');
            dotsEl.querySelectorAll('.simple-tour-dot').forEach(btn => {
                btn.addEventListener('click', () => {
                    stepIdx = Number(btn.getAttribute('data-idx')) || 0;
                    renderSlide();
                });
            });

            prevBtn.style.visibility = stepIdx === 0 ? 'hidden' : 'visible';
            if (stepIdx === SIMPLE_TOUR_SLIDES.length - 1) {
                const onDash = getCurrentPageName() === 'dashboard.html';
                nextBtn.innerHTML = onDash
                    ? '<i class="fas fa-check"></i> Got It, Let\'s Start'
                    : 'Explore Dashboard <i class="fas fa-arrow-right"></i>';
            } else {
                nextBtn.innerHTML = 'Next <i class="fas fa-arrow-right"></i>';
            }
        }

        function onKey(e) {
            if (e.key === 'Escape') {
                closeTour(false);
            } else if (e.key === 'ArrowRight') {
                if (stepIdx < SIMPLE_TOUR_SLIDES.length - 1) { stepIdx++; renderSlide(); }
                else closeTour(true);
            } else if (e.key === 'ArrowLeft') {
                if (stepIdx > 0) { stepIdx--; renderSlide(); }
            }
        }

        prevBtn.addEventListener('click', () => {
            if (stepIdx > 0) { stepIdx--; renderSlide(); }
        });
        nextBtn.addEventListener('click', () => {
            if (stepIdx < SIMPLE_TOUR_SLIDES.length - 1) {
                stepIdx++;
                renderSlide();
            } else {
                closeTour(true);
            }
        });
        closeBtn.addEventListener('click', () => closeTour(false));
        backdrop.addEventListener('click', (e) => {
            if (e.target === backdrop) closeTour(false);
        });
        document.addEventListener('keydown', onKey);

        renderSlide();
    }
    window.openSimpleTutorial = openSimpleTutorial;

    // Auto-show the tutorial once on first entry in Simple Mode on app pages
    const curPage = getCurrentPageName();
    const skipAutoPages = ['login.html', 'signup.html', 'forgot-password.html', 'privacy.html', 'terms.html', 'disclaimer.html'];
    if (document.documentElement.getAttribute('data-ui-mode') === 'simple' && !skipAutoPages.includes(curPage)) {
        try {
            if (localStorage.getItem(SIMPLE_TOUR_KEY) !== '1') {
                setTimeout(() => openSimpleTutorial(false), 260);
            }
        } catch (_) {}
    }
});
