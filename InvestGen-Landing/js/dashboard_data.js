window.onerror = function(msg, url, line) {
    const errDiv = document.createElement('div');
    errDiv.style.cssText = 'position:fixed;top:0;left:0;width:100%;background:red;color:white;z-index:9999;padding:10px;text-align:center;font-weight:bold;';
    errDiv.textContent = 'JS Error: ' + msg + ' (Line: ' + line + ')';
    document.body.appendChild(errDiv);
};

document.addEventListener('DOMContentLoaded', async () => {
    try {
        // Cache bust the JSON fetch to ensure fresh data
        const response = await fetch('data/market_data.json?t=' + new Date().getTime());
        const data = await response.json();
        
        // --- 0. Dashboard: Market Sentiment Card (Matches Sample Design with Live Current Market State) ---
        function updateMarketSentiment(regimeData, fullData) {
            const donutCircle = document.getElementById('sentiment-donut-circle');
            const donutLabel = document.getElementById('sentiment-donut-label');
            const donutVal = document.getElementById('sentiment-donut-val');
            const pctPos = document.getElementById('sentiment-pct-positive');
            const pctNeu = document.getElementById('sentiment-pct-neutral');
            const pctNeg = document.getElementById('sentiment-pct-negative');
            const summaryRegime = document.getElementById('sentiment-summary-regime');

            if (!donutCircle || !donutVal) return;

            // 1. Calculate market breadth from all PSX equities
            const allStocks = fullData?.all_stocks || [];
            let posCount = 0, negCount = 0, zeroCount = 0;
            allStocks.forEach(s => {
                const ch = Number(s.change) || 0;
                if (ch > 0) posCount++;
                else if (ch < 0) negCount++;
                else zeroCount++;
            });
            const total = Math.max(1, allStocks.length);
            const breadthPos = Math.round((posCount / total) * 100);
            const breadthNeg = Math.round((negCount / total) * 100);
            const breadthZero = Math.max(0, 100 - breadthPos - breadthNeg);

            // 2. Read HMM Macro probabilities from /api/market/regime if available
            const mReg = regimeData?.regime;
            const probs = mReg?.probabilities;
            
            let pNeg = probs?.Bearish ? Math.round(probs.Bearish) : breadthNeg;
            let pNeu = probs?.Sideways ? Math.round(probs.Sideways) : breadthZero;
            let pPos = probs?.Bullish ? Math.round(probs.Bullish) : breadthPos;

            // Ensure exact 100% total
            const totalP = pNeg + pNeu + pPos;
            if (totalP !== 100 && totalP > 0) {
                pNeu = Math.max(0, 100 - pNeg - pPos);
            }

            // 3. Determine dominant sentiment & styling
            const code = mReg?.code || (pNeg >= pPos && pNeg >= pNeu ? 'Bearish' : (pPos >= pNeg && pPos >= pNeu ? 'Bullish' : 'Sideways'));
            let dominantLabel = 'Bearish';
            let dominantPct = pNeg;
            let dominantColor = '#ef4444'; // Red

            if (code === 'Bullish' || (pPos > pNeg && pPos > pNeu)) {
                dominantLabel = 'Bullish';
                dominantPct = pPos;
                dominantColor = '#10b981'; // Green
            } else if (code === 'Sideways' || (pNeu > pPos && pNeu > pNeg)) {
                dominantLabel = 'Neutral';
                dominantPct = pNeu;
                dominantColor = '#f59e0b'; // Amber
            } else {
                dominantLabel = 'Bearish';
                dominantPct = pNeg;
                dominantColor = '#ef4444'; // Red
            }

            // 4. Update SVG Donut (Circumference: 2 * PI * 48 ≈ 301.59)
            const circumference = 301.59;
            const offset = circumference * (1 - (dominantPct / 100));

            donutCircle.style.stroke = dominantColor;
            donutCircle.style.strokeDashoffset = offset.toFixed(2);

            donutLabel.textContent = dominantLabel;
            donutLabel.style.color = dominantColor;
            donutVal.textContent = `${dominantPct}%`;

            if (pctPos) pctPos.textContent = `${pPos}%`;
            if (pctNeu) pctNeu.textContent = `${pNeu}%`;
            if (pctNeg) pctNeg.textContent = `${pNeg}%`;

            if (summaryRegime) {
                summaryRegime.textContent = mReg?.label || `Trending ${dominantLabel}`;
                summaryRegime.className = dominantLabel === 'Bullish' ? 'bullish' : (dominantLabel === 'Bearish' ? 'bearish' : 'sideways');
            }
        }

        // Initialize with local stock data
        updateMarketSentiment(null, data);
        
        // --- 1. Dashboard: Top 5 Table ---
        const dashboardTableBody = document.querySelector('#dashboard-top-5-body');
        if (dashboardTableBody) {
            dashboardTableBody.innerHTML = '';
            data.top_5.forEach(stock => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><strong><a href="stock-details.html?ticker=${stock.ticker}" style="color:var(--accent-color); text-decoration:none;">${stock.ticker}</a></strong></td>
                    <td>${stock.name}</td>
                    <td>Rs. ${stock.price}</td>
                    <td class="${stock.change > 0 ? 'bullish' : 'bearish'}">${stock.change > 0 ? '+' : ''}${stock.change}%</td>
                    <td><span class="badge ${stock.change > 0 ? 'bullish-badge' : 'bearish-badge'}">${stock.regime}</span></td>
                    <td class="text-right">
                        <a href="stock-details.html?ticker=${stock.ticker}" class="btn btn-secondary btn-sm" style="padding: 2px 8px; font-size: 0.72rem;">Details <i class="fas fa-chevron-right" style="font-size:0.6rem;"></i></a>
                    </td>
                `;
                dashboardTableBody.appendChild(tr);
            });
        }

        // --- 2. Dashboard: Watchlist Grid ---
        const watchlistGrid = document.querySelector('#dashboard-watchlist-grid');
        if (watchlistGrid) {
            watchlistGrid.innerHTML = '';
            const watchlistStocks = Object.values(data.stocks).slice(0, 2);
            watchlistStocks.forEach(stock => {
                const card = document.createElement('div');
                card.style.border = "1px solid var(--border-color)";
                card.style.borderRadius = "8px";
                card.style.padding = "1rem";
                card.style.backgroundColor = "var(--bg-primary)";
                card.style.display = "flex";
                card.style.flexDirection = "column";
                card.style.justifyContent = "space-between";
                card.style.cursor = "pointer";
                card.onclick = () => window.location.href = `stock-details.html?ticker=${stock.ticker}`;
                
                card.innerHTML = `
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <strong style="font-size: 1.1rem; color: var(--accent-color);">${stock.ticker}</strong>
                        <span style="font-size: 0.8rem; color: var(--text-secondary);">${((stock.name || stock.ticker || 'Stock')).split(' ')[0]}</span>
                    </div>
                    <div style="display: flex; align-items: baseline; gap: 0.5rem;">
                        <span style="font-size: 1.4rem; font-weight: bold;">Rs ${stock.price}</span>
                        <span class="${stock.change > 0 ? 'bullish' : 'bearish'}" style="font-size: 0.9rem;">
                            ${stock.change > 0 ? '+' : ''}${stock.change}%
                        </span>
                    </div>
                    <div style="margin-top: 0.5rem; font-size: 0.72rem; color: var(--text-muted); display: flex; justify-content: space-between; align-items: center;">
                        <span>HMM Regime: <strong>${stock.regime || 'Bearish'}</strong></span>
                        <span style="color: var(--accent-color);">Analyze &rarr;</span>
                    </div>
                `;
                watchlistGrid.appendChild(card);
            });
        }
        
        // --- 3. Market Overview & Dashboard: Dynamic Live Market Regime ---
        try {
            const mRes = await fetch('/api/market/regime');
            if (mRes.ok) {
                const mData = await mRes.json();
                const mReg = mData.regime;
                const isBull = mReg.code === 'Bullish';
                const isBear = mReg.code === 'Bearish';
                const badgeClass = isBull ? 'bullish-badge' : (isBear ? 'bearish-badge' : 'sideways-badge');
                const icon = isBull ? 'fa-arrow-trend-up' : (isBear ? 'fa-arrow-trend-down' : 'fa-arrows-alt-h');
                const sign = mData.change_pct >= 0 ? '+' : '';

                // Update Dashboard header status
                const dashPrice = document.querySelector('.market-status span.bullish, .market-status span.bearish, #dashboard-kse100-price');
                const dashPill = document.querySelector('#dashboard-regime-pill');
                if (dashPrice && !dashPrice.dataset.owner) {   // live-market.js owns this value once it has answered
                    dashPrice.className = mData.change_pct >= 0 ? 'bullish' : 'bearish';
                    dashPrice.innerHTML = `${mData.last_close.toLocaleString()} ${mData.change_pct >= 0 ? '▲ +' : '▼ '}${mData.change_pct}% <span class="demo-badge" style="background: rgba(16, 185, 129, 0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); font-size: 0.62rem; margin-left: 4px;">LAST CLOSE</span>`;
                }
                if (dashPill) {
                    dashPill.className = `regime-status-pill ${badgeClass} has-tip`;
                    dashPill.innerHTML = `
                        <i class="fas ${icon}"></i>
                        <span>${mReg.label} (${mReg.confidence}%)</span>
                        <span class="tip-box" style="top: calc(100% + 8px) !important; bottom: auto !important; left: 50% !important; transform: translateX(-50%) !important; width: 240px !important; text-align: center !important;">
                            KSE-100 Benchmark HMM Ensemble. In place since ${mReg.since} (${mReg.duration_days} days). Agreement: ${mReg.model_agreement}%.
                        </span>
                    `;
                }

                // Update Market Overview page regime pill
                const marketText = document.querySelector('#market-regime-text');
                const marketDesc = document.querySelector('#market-regime-desc');
                if (marketDesc) {
                    marketDesc.className = `regime-status-pill ${badgeClass} has-tip`;
                    marketDesc.innerHTML = `
                        <i class="fas ${icon}"></i>
                        <span id="market-regime-text">${mReg.label} (${mReg.confidence}%)</span>
                        <span class="tip-box" style="top: calc(100% + 8px) !important; bottom: auto !important; left: 50% !important; transform: translateX(-50%) !important; width: 240px !important; text-align: center !important;">
                            PSX KSE-100 Benchmark: ${mReg.label} (confidence ${mReg.confidence}%). Active since ${mReg.since}.
                        </span>
                    `;
                }

                // Update Multi-Asset Bar KSE-100 card
                const moVal = document.querySelector('#mo-kse100-val');
                const moSub = document.querySelector('#mo-kse100-sub');
                if (moVal && !moVal.dataset.owner) moVal.innerHTML = `${mData.last_close.toLocaleString()}`;
                if (moSub && !moSub.dataset.owner) moSub.innerHTML = `<span class="${mData.change_pct >= 0 ? 'bullish' : 'bearish'}">${mData.change_pct >= 0 ? '▲ +' : '▼ '}${mData.change_pct}%</span> as of ${mData.as_of}`;

                const kseMetricCard = document.querySelector('.metric-card');
                if (kseMetricCard && kseMetricCard.innerText.includes('KSE-100')) {
                    const valEl = kseMetricCard.querySelector('.metric-value');
                    const subEl = kseMetricCard.querySelector('.metric-sub');
                    if (valEl && !moVal) valEl.innerHTML = `${mData.last_close.toLocaleString()} <span class="demo-badge" style="background: rgba(16, 185, 129, 0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); font-size: 0.58rem;">LAST CLOSE</span>`;
                    if (subEl && !moSub) subEl.innerHTML = `<span class="${mData.change_pct >= 0 ? 'bullish' : 'bearish'}">${mData.change_pct >= 0 ? '▲ +' : '▼ '}${mData.change_pct}%</span> as of ${mData.as_of}`;
                }

                // Update Market Sentiment Card with live HMM probabilities and breadth
                updateMarketSentiment(mData, data);
            }
        } catch (e) {
            console.warn('Live market regime fetch fallback:', e);
            const marketText = document.querySelector('#market-regime-text');
            const marketDesc = document.querySelector('#market-regime-desc');
            if (marketText) marketText.textContent = data.market_overview?.regime || 'Sideways';
            if (marketDesc && data.market_overview?.regime?.includes('Bearish')) {
                marketDesc.className = 'regime-status-pill bearish-badge has-tip';
            }
        }

        // --- 4. Market Overview: Index Chart ---
        const indexChartContainer = document.querySelector('#index-chart-container');
        if (indexChartContainer) {
            try {
                let candles = data.market_overview?.index_chart || [];
                try {
                    const apiBase = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';
                    // Light endpoint: full 2002-today history without waiting for the regime model.
                     const kseRes = await fetch(`${apiBase}/api/stocks/KSE100/candles`);
                    if (kseRes.ok) {
                        const kseJson = await kseRes.json();
                        if (kseJson.candles && kseJson.candles.length > 0) {
                            candles = kseJson.candles;
                        }
                    }
                } catch(apiErr) {
                    console.warn("Could not fetch live KSE100 analysis, using pre-cached real data:", apiErr);
                }
                if (candles && candles.length > 0) {
                    renderChart(candles, 'index-chart-container', 'KSE100');
                }
            } catch(e) { 
                console.error("Index Chart Error:", e);
                indexChartContainer.innerHTML = '<div style="color:red;padding:20px;">Chart Error: ' + e.message + '</div>';
            }
        }

        // --- 5. Market Overview: Top Point Contributors ---
        const contributorsContainer = document.querySelector('#point-contributors-container');
        if (contributorsContainer && data.market_overview.contributors) {
            try {
                contributorsContainer.innerHTML = '';
            
            // Find max absolute value for scaling
            const maxVal = Math.max(...data.market_overview.contributors.map(c => Math.abs(c.points)));
            
            data.market_overview.contributors.forEach(contributor => {
                const isPositive = contributor.points > 0;
                const widthPercent = (Math.abs(contributor.points) / maxVal) * 100;
                
                const row = document.createElement('div');
                row.style.display = "flex";
                row.style.alignItems = "center";
                row.style.gap = "1rem";
                
                row.innerHTML = `
                    <div style="width: 50px; font-weight: 500;">${contributor.ticker}</div>
                    <div style="flex-grow: 1; display: flex; align-items: center;">
                        <div style="
                            width: ${widthPercent}%; 
                            height: 20px; 
                            background-color: ${isPositive ? '#10b981' : '#ef4444'}; 
                            border-radius: 4px;
                        "></div>
                    </div>
                    <div style="width: 60px; text-align: right; font-weight: bold; color: ${isPositive ? '#10b981' : '#ef4444'}">
                        ${isPositive ? '+' : ''}${contributor.points.toFixed(2)}
                    </div>
                `;
                contributorsContainer.appendChild(row);
            });
            } catch(e) { console.error("Contributors Error:", e); }
        }

        // --- 6. Market Overview: Commodities ---
        const commoditiesGrid = document.querySelector('#commodities-grid');
        if (commoditiesGrid && data.market_overview.commodities) {
            commoditiesGrid.innerHTML = '';
            const comms = data.market_overview.commodities;
            
            const renderCommodity = (name, dataObj) => {
                const isPositive = dataObj.change > 0;
                return `
                    <div style="padding: 1rem; border-radius: 8px; background: var(--bg-secondary); border: 1px solid var(--border-color); display: flex; justify-content: space-between; align-items: center; border-left: 4px solid ${isPositive ? '#10b981' : '#ef4444'};">
                        <span style="font-weight: 500;">${name}</span>
                        <div style="text-align: right;">
                            <div style="font-size: 1.2rem; font-weight: bold; color: var(--text-primary);">$${dataObj.price.toLocaleString()}</div>
                            <div class="${isPositive ? 'bullish' : 'bearish'}" style="font-size: 0.9rem;">${isPositive ? '+' : ''}${dataObj.change}%</div>
                        </div>
                    </div>
                `;
            };
            
            commoditiesGrid.innerHTML += renderCommodity('Gold (oz)', comms.gold);
            commoditiesGrid.innerHTML += renderCommodity('Silver', comms.silver);
            commoditiesGrid.innerHTML += renderCommodity('Crude Oil (WTI)', comms.crude_oil);
            commoditiesGrid.innerHTML += renderCommodity('Copper', comms.copper);
        }
        
        // --- 7. Stock Report Data ---
        const stockReportTitle = document.querySelector('#stock-report-title');
        if (stockReportTitle) {
            const urlParams = new URLSearchParams(window.location.search);
            const currentTicker = urlParams.get('ticker') || 'ENGRO';
            const stock = data.stocks[currentTicker];
            if(stock) {
                stockReportTitle.innerHTML = `${stock.ticker} <span style="font-size: 1.2rem; color: var(--text-secondary); font-weight: normal;">${stock.name || stock.ticker || ''}</span>`;
                
                document.querySelectorAll('.dynamic-ticker').forEach(el => {
                    el.textContent = stock.ticker;
                });
                
                const headerPrice = document.querySelector('#stock-price-header');
                if (headerPrice) headerPrice.innerHTML = `Rs. ${stock.price} <span class="${stock.change > 0 ? 'bullish' : 'bearish'}" style="font-size: 1.1rem; margin-left: 0.5rem;">${stock.change > 0 ? '+' : ''}${stock.change}% Today</span>`;
                
                const confidenceEl = document.querySelector('#stock-confidence');
                if(confidenceEl) confidenceEl.textContent = `${stock.confidence}% Confidence`;
                
                const summaryEl = document.querySelector('#stock-ai-summary');
                if (summaryEl) summaryEl.innerHTML = `<strong>AI Summary:</strong> ${stock.ai_summary}`;
                
                const disconfEl = document.querySelector('#stock-disconf-summary');
                if(disconfEl) disconfEl.textContent = stock.disconfirmation;
                
                const metricRegime = document.querySelector('#metric-regime');
                if(metricRegime) metricRegime.textContent = stock.regime;
                
                const metricRsi = document.querySelector('#metric-rsi');
                if(metricRsi) metricRsi.textContent = stock.rsi;
                
                const metricMacd = document.querySelector('#metric-macd');
                if(metricMacd) metricMacd.textContent = stock.macd;
                
                const metricPe = document.querySelector('#metric-pe');
                if(metricPe) metricPe.textContent = stock.pe + 'x';
                
                const metricVolume = document.querySelector('#metric-volume');
                if(metricVolume) metricVolume.textContent = stock.volume;

                const metricMarketCap = document.querySelector('#metric-market-cap');
                if(metricMarketCap) metricMarketCap.textContent = stock.market_cap;

                // Render Chart
                if (window.LightweightCharts && stock.chart_data) {
                    try {
                        renderChart(stock.chart_data, 'lightweight-chart-container', currentTicker);
                        // The cached JSON can be shorter than the real history: swap in the full series when it arrives.
                        fetchFullCandles(currentTicker).then(full => {
                            if (full && full.length > stock.chart_data.length) renderChart(full, 'lightweight-chart-container', currentTicker);
                        });
                    } catch(e) { console.error("Stock Chart Error:", e); }
                }
            }
        }
        
    } catch (error) {
        console.error("Error loading market data:", error);
        
        // Show the error on screen so the user can see it!
        const errDiv = document.createElement('div');
        errDiv.style.cssText = 'position:fixed;top:0;left:0;width:100%;background:red;color:white;z-index:9999;padding:20px;text-align:center;font-weight:bold;font-size:1.2rem;';
        errDiv.innerHTML = 'Failed to load market_data.json!<br><br>Detailed Error: ' + error.message + '<br><br>Make sure your python web server is running and you generated the data.';
        document.body.appendChild(errDiv);
    }
});

// Full OHLCV history for a ticker from the backend (null if the API is not reachable).
async function fetchFullCandles(ticker) {
    try {
        const apiBase = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';
        const r = await fetch(`${apiBase}/api/stocks/${encodeURIComponent(ticker)}/candles`);
        if (!r.ok) return null;
        const j = await r.json();
        return j.candles && j.candles.length ? j.candles : null;
    } catch (e) { return null; }
}

function renderChart(chartData, containerId, liveSymbol) {
    if (!window.LightweightCharts) {
        console.warn("LightweightCharts library not loaded.");
        return;
    }

    const chartContainer = document.getElementById(containerId);
    if (!chartContainer) return;
    
    chartContainer.innerHTML = ''; // Clear placeholder
    chartContainer.style.display = 'block';
    
    // Detect dark mode
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const textColor = isDark ? '#94a3b8' : '#475569';
    
    // Measure exact container width upfront before creating chart
    const initialWidth = Math.floor(chartContainer.getBoundingClientRect().width || chartContainer.clientWidth || 800);
    const initialHeight = chartContainer.clientHeight || 380;
    
    const chart = LightweightCharts.createChart(chartContainer, {
        width: initialWidth,
        height: initialHeight,
        layout: {
            background: { type: 'solid', color: 'transparent' },
            textColor: textColor,
            fontFamily: "'Plus Jakarta Sans', sans-serif",
            fontSize: 11,
        },
        grid: {
            vertLines: { color: isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)' },
            horzLines: { color: isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)' },
        },
        timeScale: {
            borderColor: isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)',
            fixLeftEdge: false,
            fixRightEdge: false,
            rightOffset: 5,
            barSpacing: 10,
            minBarSpacing: 1,
            lockVisibleTimeRangeOnResize: false,
        },
        handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
        handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
    });

    const candlestickSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {
        upColor: '#10b981',
        downColor: '#ef4444',
        borderVisible: false,
        wickUpColor: '#10b981',
        wickDownColor: '#ef4444',
    });

    // Ensure data is sorted chronologically
    const sortedData = [...chartData].sort((a, b) => new Date(a.time) - new Date(b.time));

    // Set data and fit synchronously immediately (no setTimeout or rAF delay that causes visual jump)
    candlestickSeries.setData(sortedData);
    chart.timeScale().fitContent();

    // Guarded ResizeObserver: only resize if dimensions genuinely change (e.g. window resize), not on initial mount
    let lastWidth = initialWidth;
    if (window.ResizeObserver) {
        const ro = new ResizeObserver(entries => {
            for (const entry of entries) {
                const newWidth = Math.floor(entry.contentRect.width);
                if (newWidth > 0 && Math.abs(newWidth - lastWidth) > 3) {
                    lastWidth = newWidth;
                    chart.applyOptions({ width: newWidth });
                    chart.timeScale().fitContent();
                }
            }
        });
        ro.observe(chartContainer);
    }

    // Live OHLC Legend on Crosshair Move
    const legendEl = document.getElementById('index-chart-legend');
    function updateLegend(candle) {
        if (!legendEl || !candle) return;
        const change = ((candle.close - candle.open) / candle.open) * 100;
        const isUp = change >= 0;
        const colorClass = isUp ? 'bullish' : 'bearish';
        const sign = isUp ? '+' : '';
        const timeStr = typeof candle.time === 'string' ? candle.time : new Date(candle.time * 1000).toISOString().split('T')[0];
        legendEl.innerHTML = `
            <span><strong style="color:var(--text-primary);">${timeStr}</strong></span>
            <span>O: <strong>${Number(candle.open).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>H: <strong>${Number(candle.high).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>L: <strong>${Number(candle.low).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>C: <strong>${Number(candle.close).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span class="${colorClass}"><strong>${sign}${change.toFixed(2)}%</strong></span>
        `;
    }

    if (sortedData.length > 0) {
        updateLegend(sortedData[sortedData.length - 1]);
    }

    chart.subscribeCrosshairMove(param => {
        if (param.time && param.seriesData) {
            const candle = param.seriesData.get(candlestickSeries);
            if (candle) {
                updateLegend(candle);
                return;
            }
        }
        if (sortedData.length > 0) {
            updateLegend(sortedData[sortedData.length - 1]);
        }
    });

    if (liveSymbol && window.LiveCandle) {
        LiveCandle.start({ series: candlestickSeries, symbol: () => liveSymbol, getLastCandle: () => sortedData[sortedData.length - 1] });
    }

    // Shared range filter (presets + From/To year). Moves the visible window only: no re-slicing, no re-fetch.
    const firstFilterBtn = document.querySelector('.filter-btn');
    const rangeMount = document.getElementById('chart-filters-container') || (firstFilterBtn && firstFilterBtn.parentElement);
    if (rangeMount && window.ChartRange) {
        ChartRange.attach({ chart, getCandles: () => sortedData, mount: rangeMount });
    }
}
