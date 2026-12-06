// InvestOPak Core JavaScript - Warm-Emerald Topbar Shell, Global PSX Search, Theme & Auth Hydration

(function () {
    // Immediate theme paint to avoid flash
    try {
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme === 'dark') {
            document.documentElement.setAttribute('data-theme', 'dark');
        } else {
            document.documentElement.setAttribute('data-theme', 'light');
        }
    } catch (_) {}
})();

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
        { href: 'dashboard.html', icon: 'fa-chart-pie', label: 'Dashboard', match: ['dashboard.html'] },
        { href: 'screener-demo.html', icon: 'fa-sliders', label: 'AI Screener', match: ['screener-demo.html', 'screener.html'] },
        { href: 'forecasting-lab.html', icon: 'fa-chart-line', label: 'Forecasting', match: ['forecasting-lab.html', 'stock-details.html', 'stock-report.html'] },
        { href: 'portfolio.html', icon: 'fa-briefcase', label: 'Portfolio', match: ['portfolio.html', 'watchlist.html'] },
    ];
    const moreLinks = [
        { href: 'market-overview.html', icon: 'fa-globe', label: 'Market Overview' },
        { href: 'pattern-terminal.html', icon: 'fa-wand-magic-sparkles', label: 'Pattern Terminal' },
        { href: 'all-stocks.html', icon: 'fa-layer-group', label: 'All PSX Stocks' },
        { href: 'track-record.html', icon: 'fa-tachometer-alt', label: 'System Accuracy' },
        { href: 'calibration.html', icon: 'fa-bullseye', label: 'Confidence Calibration' },
        { href: 'watchlist.html', icon: 'fa-star', label: 'Watchlist' },
        { href: 'compare.html', icon: 'fa-code-compare', label: 'Compare Stocks' },
        { href: 'how-it-works.html', icon: 'fa-circle-info', label: 'How It Works' },
        { href: 'settings.html', icon: 'fa-cog', label: 'Settings' },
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
        return `<a href="${item.href}" class="psx-pill-link${active}"><i class="fas ${item.icon}"></i><span>${item.label}</span></a>`;
    }).join('');

    const moreLinksHtml = moreLinks.map((item) => {
        const active = item.href === page ? ' class="active"' : '';
        return `<a href="${item.href}"${active}><i class="fas ${item.icon}"></i><span>${item.label}</span></a>`;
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
            '    <span><strong>Research &amp; Diagnostic Notice:</strong> Indicators, pattern detections, calibrated forecasts, and conflict checks are quantitative decision-support tools — never guaranteed buy/sell signals or financial advice.</span>' +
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
});
