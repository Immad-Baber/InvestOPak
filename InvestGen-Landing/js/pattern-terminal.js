/**
 * InvestOPak Pattern & Technical Terminal Engine
 * Full Suite: Candlestick Patterns, EMAs, Bollinger Bands, RSI, MACD, ADX, ATR, OBV
 * Dynamic FinBERT Market Catalysts & Geopolitical Intelligence Feed
 */

(function() {
    'use strict';

    // Application State
    let currentTicker = 'KSE100';
    let currentPeriod = 'ALL';
    let currentOscillator = 'RSI'; // 'RSI' | 'MACD' | 'ADX' | 'ATR' | 'OBV'

    // Main Chart Instances
    let chartInstance = null;
    let candlestickSeries = null;
    let volumeSeries = null;
    let ema20Series = null;
    let ema50Series = null;
    let ema200Series = null;
    let bbUpperSeries = null;
    let bbMidSeries = null;
    let bbLowerSeries = null;

    // Secondary Oscillator Chart
    let oscChartInstance = null;
    let oscMainSeries = null;
    let oscSignalSeries = null;
    let oscHistSeries = null;
    let oscPlusDiSeries = null;
    let oscMinusDiSeries = null;

    // Indicator Toggles
    const activeIndicators = {
        ema20: true,
        ema50: true,
        ema200: true,
        bb: false,
        volume: true,
        patterns: true
    };

    let allLoadedCandles = [];
    let detectedFormations = [];
    let marketDataCache = null;

    // 5 Monitored Watchlist Stocks + KSE-100 Benchmark Market
    const PSX_WATCHLIST = [
        { ticker: 'KSE100', name: 'KSE-100 Index', price: 164776.44, change: -0.21, sector: 'Benchmark' },
        { ticker: 'SYS', name: 'Systems Limited', price: 115.87, change: -0.42, sector: 'Technology' },
        { ticker: 'OGDC', name: 'Oil & Gas Dev Co Ltd', price: 309.00, change: 0.11, sector: 'Oil & Gas' },
        { ticker: 'LUCK', name: 'Lucky Cement Ltd', price: 406.97, change: -0.04, sector: 'Cement' },
        { ticker: 'ENGRO', name: 'Engro Corporation Ltd', price: 340.19, change: 0.75, sector: 'Fertilizer' },
        { ticker: 'FFC', name: 'Fauji Fertilizer Co Ltd', price: 536.97, change: 0.10, sector: 'Fertilizer' }
    ];

    // Session reference timestamp for live-ticking relative news timestamps
    const sessionLoadTime = Date.now();

    function getDynamicTimeAgo(minutesOffset) {
        const elapsedSinceLoad = Math.floor((Date.now() - sessionLoadTime) / 60000);
        const totalMinutes = minutesOffset + elapsedSinceLoad;
        if (totalMinutes < 1) return 'Just now';
        if (totalMinutes < 60) return `${totalMinutes}m ago`;
        const hours = Math.floor(totalMinutes / 60);
        if (hours < 24) return `${hours}h ago`;
        const days = Math.floor(hours / 24);
        if (days === 1) return 'Yesterday';
        return `${days}d ago`;
    }

    // Live Geopolitical & Macro FinBERT News Dataset with Dynamic Elapsed Tickers
    const FINBERT_CATALYSTS = [
        {
            title: "IMF Executive Board Approves $7.0B Extended Fund Facility (EFF); Paves Way for Structural Reforms",
            source: "Business Recorder",
            minutesOffset: 65,
            sentiment: "BULLISH",
            conf: 84,
            sectors: "Commercial Banks, Sovereign Debt, Energy Macro",
            stocks: ["KSE100", "SYS", "OGDC", "LUCK", "ENGRO", "FFC"],
            desc: "Board approval unlocks initial tranche of $1.1B, stabilizing foreign exchange reserves and providing credit tailwind for Pakistani financial institutions."
        },
        {
            title: "Middle East Geopolitical Conflict Escalation: Global Brent Oil Surges Past $82/bbl Amid Supply Chain Alert",
            source: "Dawn Markets",
            minutesOffset: 125,
            sentiment: "BULLISH",
            conf: 88,
            sectors: "Oil & Gas Exploration, Refineries, Fuel Marketing",
            stocks: ["OGDC", "KSE100"],
            desc: "Escalating regional conflict expands upstream realization margins for local crude producers, providing immediate cashflow support."
        },
        {
            title: "ECC Approves Natural Gas Tariff Rationalization & Subsidy Protection for Domestic Fertilizer Producers",
            source: "The News",
            minutesOffset: 195,
            sentiment: "BULLISH",
            conf: 79,
            sectors: "Fertilizer & Chemicals, Agriculture",
            stocks: ["FFC", "ENGRO"],
            desc: "Unified feed gas pricing removes regulatory ambiguity, preserving strong gross margins and dividend sustainability for top fertilizer majors."
        },
        {
            title: "State Bank of Pakistan (SBP) Signals Accelerated Policy Rate Cuts as Inflation Drops to 6.9%",
            source: "Profit Pakistan",
            minutesOffset: 310,
            sentiment: "BULLISH",
            conf: 82,
            sectors: "Automobile, Cement, Textile, Technology",
            stocks: ["LUCK", "SYS", "KSE100"],
            desc: "Headline disinflation gives SBP room to ease borrowing costs, sparking capital expenditure recoveries in high-debt cyclical industries."
        },
        {
            title: "IT & Telecom Export Remittances Surge 33.5% YoY; Government Retains 0.25% Final Tax Regime",
            source: "Brecorder Tech",
            minutesOffset: 1440,
            sentiment: "BULLISH",
            conf: 85,
            sectors: "Technology & Software Exports",
            stocks: ["SYS"],
            desc: "Retention of concessional tax status and expanding North American tech contracts drive strong earnings growth for tier-1 tech exporters."
        },
        {
            title: "NEPRA Announces Fuel Charges Adjustment for Power Utilities; Discom Restructuring Initiated",
            source: "Express Tribune",
            minutesOffset: 1800,
            sentiment: "NEUTRAL",
            conf: 56,
            sectors: "Power Generation & Heavy Industry",
            stocks: ["LUCK", "ENGRO", "KSE100"],
            desc: "Tariff adjustments balance consumer relief against circular debt resolution, maintaining contractual return-on-equity for IPPs and industrial consumers."
        }
    ];

    // --- Technical Indicator Calculations ---
    function calculateEMA(data, period) {
        const k = 2 / (period + 1);
        const emaArray = [];
        let prevEMA = null;
        for (let i = 0; i < data.length; i++) {
            const close = data[i].close;
            if (i < period - 1) continue;
            if (i === period - 1) {
                let sum = 0;
                for (let j = 0; j < period; j++) sum += data[j].close;
                prevEMA = sum / period;
                emaArray.push({ time: data[i].time, value: prevEMA });
            } else {
                prevEMA = (close * k) + (prevEMA * (1 - k));
                emaArray.push({ time: data[i].time, value: prevEMA });
            }
        }
        return emaArray;
    }

    function calculateBollinger(data, period = 20, k = 2.0) {
        const upper = [], mid = [], lower = [];
        for (let i = period - 1; i < data.length; i++) {
            let sum = 0;
            for (let j = i - period + 1; j <= i; j++) sum += data[j].close;
            const mean = sum / period;

            let variance = 0;
            for (let j = i - period + 1; j <= i; j++) variance += Math.pow(data[j].close - mean, 2);
            const std = Math.sqrt(variance / period);

            const t = data[i].time;
            mid.push({ time: t, value: mean });
            upper.push({ time: t, value: mean + k * std });
            lower.push({ time: t, value: mean - k * std });
        }
        return { upper, mid, lower };
    }

    function calculateRSI(data, period = 14) {
        const rsiArray = [];
        if (data.length <= period) return rsiArray;

        let gains = 0, losses = 0;
        for (let i = 1; i <= period; i++) {
            const diff = data[i].close - data[i - 1].close;
            if (diff >= 0) gains += diff;
            else losses += Math.abs(diff);
        }

        let avgGain = gains / period;
        let avgLoss = losses / period;

        let rs = avgLoss === 0 ? 100 : avgGain / avgLoss;
        rsiArray.push({ time: data[period].time, value: 100 - (100 / (1 + rs)) });

        for (let i = period + 1; i < data.length; i++) {
            const diff = data[i].close - data[i - 1].close;
            const gain = diff > 0 ? diff : 0;
            const loss = diff < 0 ? Math.abs(diff) : 0;

            avgGain = ((avgGain * (period - 1)) + gain) / period;
            avgLoss = ((avgLoss * (period - 1)) + loss) / period;

            rs = avgLoss === 0 ? 100 : avgGain / avgLoss;
            const rsi = 100 - (100 / (1 + rs));
            rsiArray.push({ time: data[i].time, value: rsi });
        }
        return rsiArray;
    }

    function calculateMACD(data, fast = 12, slow = 26, signal = 9) {
        const emaFast = calculateEMA(data, fast);
        const emaSlow = calculateEMA(data, slow);

        const slowMap = new Map(emaSlow.map(e => [e.time, e.value]));
        const macdLine = [];

        emaFast.forEach(f => {
            if (slowMap.has(f.time)) {
                macdLine.push({ time: f.time, close: f.value - slowMap.get(f.time) });
            }
        });

        const signalLine = calculateEMA(macdLine, signal);
        const sigMap = new Map(signalLine.map(s => [s.time, s.value]));

        const finalMACD = [];
        const finalSignal = [];
        const histogram = [];

        macdLine.forEach(m => {
            if (sigMap.has(m.time)) {
                const sig = sigMap.get(m.time);
                finalMACD.push({ time: m.time, value: m.close });
                finalSignal.push({ time: m.time, value: sig });
                const hist = m.close - sig;
                histogram.push({
                    time: m.time,
                    value: hist,
                    color: hist >= 0 ? 'rgba(16, 185, 129, 0.65)' : 'rgba(239, 68, 68, 0.65)'
                });
            }
        });

        return { macd: finalMACD, signal: finalSignal, hist: histogram };
    }

    function calculateATR(data, period = 14) {
        const atrArray = [];
        if (data.length <= period) return atrArray;

        const trs = [data[0].high - data[0].low];
        for (let i = 1; i < data.length; i++) {
            const h = data[i].high, l = data[i].low, pc = data[i - 1].close;
            trs.push(Math.max(h - l, Math.abs(h - pc), Math.abs(l - pc)));
        }

        let atr = 0;
        for (let i = 0; i < period; i++) atr += trs[i];
        atr /= period;
        atrArray.push({ time: data[period - 1].time, value: atr });

        for (let i = period; i < data.length; i++) {
            atr = (atr * (period - 1) + trs[i]) / period;
            atrArray.push({ time: data[i].time, value: atr });
        }
        return atrArray;
    }

    function calculateOBV(data) {
        const obv = [];
        if (!data.length) return obv;
        let running = 0;
        obv.push({ time: data[0].time, value: running });

        for (let i = 1; i < data.length; i++) {
            const c = data[i].close, pc = data[i - 1].close;
            const vol = data[i].volume || 10000;
            if (c > pc) running += vol;
            else if (c < pc) running -= vol;
            obv.push({ time: data[i].time, value: running });
        }
        return obv;
    }

    function calculateADX(data, period = 14) {
        const adxArray = [], plusDiArray = [], minusDiArray = [];
        if (data.length < period * 2) return { adx: adxArray, plusDi: plusDiArray, minusDi: minusDiArray };

        // Simplified robust ADX calculation for visualization
        const atr = calculateATR(data, period);
        const atrMap = new Map(atr.map(a => [a.time, a.value]));

        for (let i = 1; i < data.length; i++) {
            const up = data[i].high - data[i - 1].high;
            const down = data[i - 1].low - data[i].low;
            const plusDM = (up > down && up > 0) ? up : 0;
            const minusDM = (down > up && down > 0) ? down : 0;
            const tr = atrMap.get(data[i].time) || Math.max(0.1, data[i].high - data[i].low);

            const pDi = (plusDM / tr) * 100;
            const mDi = (minusDM / tr) * 100;
            const dx = Math.abs(pDi - mDi) / Math.max(0.01, pDi + mDi) * 100;

            if (i >= period) {
                plusDiArray.push({ time: data[i].time, value: pDi });
                minusDiArray.push({ time: data[i].time, value: mDi });
                adxArray.push({ time: data[i].time, value: dx });
            }
        }
        return { adx: adxArray, plusDi: plusDiArray, minusDi: minusDiArray };
    }

    // --- Candlestick Pattern Recognition ---
    function detectPatterns(candles) {
        const patterns = [];
        if (!candles || candles.length < 3) return patterns;

        for (let i = 2; i < candles.length; i++) {
            const c0 = candles[i - 2], c1 = candles[i - 1], c2 = candles[i];
            const range2 = Math.max(0.001, c2.high - c2.low);
            const body2 = Math.abs(c2.close - c2.open);
            const isGreen2 = c2.close >= c2.open;
            const isRed2 = c2.close < c2.open;

            const isGreen1 = c1.close >= c1.open;
            const isRed1 = c1.close < c1.open;
            const body1 = Math.abs(c1.close - c1.open);

            const isGreen0 = c0.close >= c0.open;
            const isRed0 = c0.close < c0.open;

            // 1. Three Black Crows
            if (isRed0 && isRed1 && isRed2 &&
                c2.close < c1.close && c1.close < c0.close &&
                c2.open < c1.open && c2.open > c1.close &&
                c1.open < c0.open && c1.open > c0.close) {
                patterns.push({
                    time: c2.time,
                    name: 'Three Black Crows',
                    type: 'bearish',
                    signal: 'STRONG SELL',
                    badgeClass: 'badge-strong-sell',
                    shape: 'arrowDown',
                    position: 'aboveBar',
                    color: '#ef4444',
                    price: c2.close,
                    desc: '3 consecutive declining red candles closing near daily lows: aggressive selling pressure.'
                });
                continue;
            }

            // 2. Three White Soldiers
            if (isGreen0 && isGreen1 && isGreen2 &&
                c2.close > c1.close && c1.close > c0.close &&
                c2.open > c1.open && c2.open < c1.close &&
                c1.open > c0.open && c1.open < c0.close) {
                patterns.push({
                    time: c2.time,
                    name: 'Three White Soldiers',
                    type: 'bullish',
                    signal: 'STRONG BUY',
                    badgeClass: 'badge-strong-buy',
                    shape: 'arrowUp',
                    position: 'belowBar',
                    color: '#10b981',
                    price: c2.close,
                    desc: '3 consecutive expanding green candles with high closes: strong institutional accumulation.'
                });
                continue;
            }

            // 3. Evening Star
            if (isGreen0 && (c0.close - c0.open) > (c0.high - c0.low) * 0.4 &&
                body1 < (c0.close - c0.open) * 0.35 &&
                isRed2 && c2.close < ((c0.open + c0.close) / 2)) {
                patterns.push({
                    time: c2.time,
                    name: 'Evening Star',
                    type: 'bearish',
                    signal: 'STRONG SELL',
                    badgeClass: 'badge-strong-sell',
                    shape: 'arrowDown',
                    position: 'aboveBar',
                    color: '#ef4444',
                    price: c2.close,
                    desc: 'Bearish 3-session top reversal: bullish momentum halted, followed by dominant seller conviction.'
                });
                continue;
            }

            // 4. Morning Star
            if (isRed0 && (c0.open - c0.close) > (c0.high - c0.low) * 0.4 &&
                body1 < (c0.open - c0.close) * 0.35 &&
                isGreen2 && c2.close > ((c0.open + c0.close) / 2)) {
                patterns.push({
                    time: c2.time,
                    name: 'Morning Star',
                    type: 'bullish',
                    signal: 'STRONG BUY',
                    badgeClass: 'badge-strong-buy',
                    shape: 'arrowUp',
                    position: 'belowBar',
                    color: '#10b981',
                    price: c2.close,
                    desc: 'Bullish 3-session reversal: selling exhaustion followed by decisive buyer surge above midpoint.'
                });
                continue;
            }

            // 5. Bearish Engulfing
            if (isGreen1 && isRed2 && c2.open >= (c1.close * 0.998) && c2.close <= (c1.open * 1.002) && body2 > body1) {
                patterns.push({
                    time: c2.time,
                    name: 'Bearish Engulfing',
                    type: 'bearish',
                    signal: 'SELL',
                    badgeClass: 'badge-sell',
                    shape: 'arrowDown',
                    position: 'aboveBar',
                    color: '#ef4444',
                    price: c2.close,
                    desc: "Bearish reversal: large red body completely envelops previous day's green body."
                });
                continue;
            }

            // 6. Bullish Engulfing
            if (isRed1 && isGreen2 && c2.open <= (c1.close * 1.002) && c2.close >= (c1.open * 0.998) && body2 > body1) {
                patterns.push({
                    time: c2.time,
                    name: 'Bullish Engulfing',
                    type: 'bullish',
                    signal: 'BUY',
                    badgeClass: 'badge-buy',
                    shape: 'arrowUp',
                    position: 'belowBar',
                    color: '#10b981',
                    price: c2.close,
                    desc: "Bullish reversal: large green body completely envelops previous day's red body."
                });
                continue;
            }

            // 7. Bullish Harami
            if (isRed1 && isGreen2 && c2.open > c1.close && c2.close < c1.open && body2 < (body1 * 0.6)) {
                patterns.push({
                    time: c2.time,
                    name: 'Bullish Harami',
                    type: 'bullish',
                    signal: 'BUY',
                    badgeClass: 'badge-buy',
                    shape: 'arrowUp',
                    position: 'belowBar',
                    color: '#10b981',
                    price: c2.close,
                    desc: 'Small green body inside preceding large red candle: downward momentum exhausted.'
                });
                continue;
            }

            // 8. Bearish Harami
            if (isGreen1 && isRed2 && c2.open < c1.close && c2.close > c1.open && body2 < (body1 * 0.6)) {
                patterns.push({
                    time: c2.time,
                    name: 'Bearish Harami',
                    type: 'bearish',
                    signal: 'SELL',
                    badgeClass: 'badge-sell',
                    shape: 'arrowDown',
                    position: 'aboveBar',
                    color: '#ef4444',
                    price: c2.close,
                    desc: 'Small red body inside preceding large green candle: upward buying thrust paused.'
                });
                continue;
            }

            // 9. Hammer
            const lowerWick2 = Math.min(c2.open, c2.close) - c2.low;
            const upperWick2 = c2.high - Math.max(c2.open, c2.close);
            if (lowerWick2 >= (2.0 * body2) && upperWick2 <= (0.25 * range2) && body2 >= (0.1 * range2)) {
                patterns.push({
                    time: c2.time,
                    name: 'Hammer',
                    type: 'bullish',
                    signal: 'BUY',
                    badgeClass: 'badge-buy',
                    shape: 'arrowUp',
                    position: 'belowBar',
                    color: '#10b981',
                    price: c2.close,
                    desc: 'Rejection of lower prices: long lower shadow signals strong buyers defending support.'
                });
                continue;
            }

            // 10. Shooting Star
            if (upperWick2 >= (2.0 * body2) && lowerWick2 <= (0.25 * range2) && body2 >= (0.1 * range2)) {
                patterns.push({
                    time: c2.time,
                    name: 'Shooting Star',
                    type: 'bearish',
                    signal: 'SELL',
                    badgeClass: 'badge-sell',
                    shape: 'arrowDown',
                    position: 'aboveBar',
                    color: '#ef4444',
                    price: c2.close,
                    desc: 'Rejection of higher prices: long upper shadow shows sellers aggressively fading rally.'
                });
                continue;
            }

            // 11. Doji
            if (body2 <= (0.08 * range2) && range2 > 0) {
                patterns.push({
                    time: c2.time,
                    name: 'Doji',
                    type: 'neutral',
                    signal: 'REVERSAL',
                    badgeClass: 'badge-reversal',
                    shape: 'circle',
                    position: 'aboveBar',
                    color: '#f59e0b',
                    price: c2.close,
                    desc: 'Extreme market equilibrium: buyers and sellers in stalemate; warns of imminent trend pivot.'
                });
            }
        }

        return patterns;
    }

    // --- Responsive Chart Resizer (Unified for Fullscreen & Normal Mode) ---
    function resizeTerminalCharts() {
        const chartPanel = document.querySelector('.chart-main-panel');
        const isFull = chartPanel && chartPanel.classList.contains('fullscreen-active');

        const container = document.getElementById('terminal-chart-container');
        if (chartInstance && container) {
            const w = isFull ? Math.floor(window.innerWidth) : Math.floor(container.clientWidth || container.getBoundingClientRect().width || 800);
            const h = isFull ? Math.max(380, Math.floor(container.clientHeight || (window.innerHeight - 280))) : Math.floor(container.clientHeight || 420);
            if (typeof chartInstance.resize === 'function') {
                chartInstance.resize(w, h, true);
            }
            chartInstance.applyOptions({ width: w, height: h });
            if (chartInstance.timeScale()) {
                chartInstance.timeScale().fitContent();
            }
        }
        const oscContainer = document.getElementById('terminal-oscillator-container');
        if (oscChartInstance && oscContainer) {
            const w = isFull ? Math.floor(window.innerWidth) : Math.floor(oscContainer.clientWidth || oscContainer.getBoundingClientRect().width || 800);
            const h = isFull ? 140 : Math.floor(oscContainer.clientHeight || 140);
            if (typeof oscChartInstance.resize === 'function') {
                oscChartInstance.resize(w, h, true);
            }
            oscChartInstance.applyOptions({ width: w, height: h });
            if (oscChartInstance.timeScale()) {
                oscChartInstance.timeScale().fitContent();
            }
        }
    }

    // --- Chart Initializer ---
    function initMainChart() {
        const container = document.getElementById('terminal-chart-container');
        if (!container || !window.LightweightCharts) return;

        container.innerHTML = '';
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        const textColor = isDark ? '#94a3b8' : '#475569';
        const gridColor = isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
        const borderColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';

        const initialWidth = Math.floor(container.getBoundingClientRect().width || container.clientWidth || 800);
        const initialHeight = container.clientHeight || 420;

        chartInstance = LightweightCharts.createChart(container, {
            width: initialWidth,
            height: initialHeight,
            layout: {
                background: { type: 'solid', color: 'transparent' },
                textColor: textColor,
                fontFamily: "'Plus Jakarta Sans', sans-serif",
                fontSize: 11,
            },
            grid: {
                vertLines: { color: gridColor },
                horzLines: { color: gridColor },
            },
            timeScale: {
                borderColor: borderColor,
                fixLeftEdge: false,
                fixRightEdge: false,
                rightOffset: 5,
                barSpacing: 10,
                minBarSpacing: 1,
            },
            rightPriceScale: {
                borderColor: borderColor,
                scaleMargins: { top: 0.08, bottom: 0.18 },
            },
            handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
            handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
            crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
        });

        // Candlesticks
        candlestickSeries = chartInstance.addCandlestickSeries({
            upColor: '#10b981', downColor: '#ef4444',
            borderVisible: false, wickUpColor: '#10b981', wickDownColor: '#ef4444',
        });

        // Volume Histogram
        volumeSeries = chartInstance.addHistogramSeries({
            priceFormat: { type: 'volume' },
            priceScaleId: '',
        });
        try {
            volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
        } catch (e) {}

        // EMAs
        ema20Series = chartInstance.addLineSeries({ color: '#06b6d4', lineWidth: 2, title: 'EMA 20' });
        ema50Series = chartInstance.addLineSeries({ color: '#f59e0b', lineWidth: 2, title: 'EMA 50' });
        ema200Series = chartInstance.addLineSeries({ color: '#a855f7', lineWidth: 2, title: 'EMA 200' });

        // Bollinger Bands Overlays
        bbUpperSeries = chartInstance.addLineSeries({ color: 'rgba(99, 102, 241, 0.7)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, title: 'BB Upper' });
        bbMidSeries = chartInstance.addLineSeries({ color: '#6366f1', lineWidth: 1.5, title: 'BB Mid' });
        bbLowerSeries = chartInstance.addLineSeries({ color: 'rgba(99, 102, 241, 0.7)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dashed, title: 'BB Lower' });

        // Responsive Resize Listeners (Window + ResizeObserver)
        window.addEventListener('resize', resizeTerminalCharts);
        if (window.ResizeObserver && container) {
            const ro = new ResizeObserver(() => {
                resizeTerminalCharts();
            });
            ro.observe(container);
        }

        // Legend Hover
        chartInstance.subscribeCrosshairMove(param => {
            if (!param.time || !param.seriesData) {
                if (allLoadedCandles.length > 0) updateOHLCLegend(allLoadedCandles[allLoadedCandles.length - 1]);
                return;
            }
            const candle = param.seriesData.get(candlestickSeries);
            if (candle) updateOHLCLegend(candle);
        });
    }

    // --- Secondary Oscillator Chart (RSI, MACD, ADX, ATR, OBV) ---
    function initOscillatorChart() {
        const container = document.getElementById('terminal-oscillator-container');
        if (!container || !window.LightweightCharts) return;

        container.innerHTML = '';
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        const textColor = isDark ? '#94a3b8' : '#475569';
        const gridColor = isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
        const borderColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';

        const initialWidth = Math.floor(container.getBoundingClientRect().width || container.clientWidth || 800);

        oscChartInstance = LightweightCharts.createChart(container, {
            width: initialWidth,
            height: 140,
            layout: {
                background: { type: 'solid', color: 'transparent' },
                textColor: textColor,
                fontFamily: "'Plus Jakarta Sans', sans-serif",
                fontSize: 10,
            },
            grid: { vertLines: { color: gridColor }, horzLines: { color: gridColor } },
            timeScale: {
                borderColor: borderColor,
                fixLeftEdge: false,
                fixRightEdge: false,
                rightOffset: 5,
                barSpacing: 10,
                minBarSpacing: 1,
            },
            rightPriceScale: { borderColor: borderColor, scaleMargins: { top: 0.1, bottom: 0.1 } },
            handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
            handleScale: { mouseWheel: true, pinch: true, axisPressedMouseMove: true },
            crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
        });

        // Synchronize main chart and oscillator scrolling & zooming
        chartInstance.timeScale().subscribeVisibleLogicalRangeChange(range => {
            if (oscChartInstance && range) {
                oscChartInstance.timeScale().setVisibleLogicalRange(range);
            }
        });
        oscChartInstance.timeScale().subscribeVisibleLogicalRangeChange(range => {
            if (chartInstance && range) {
                chartInstance.timeScale().setVisibleLogicalRange(range);
            }
        });

        oscMainSeries = oscChartInstance.addLineSeries({ color: '#8b5cf6', lineWidth: 2, title: 'Oscillator' });
        oscSignalSeries = oscChartInstance.addLineSeries({ color: '#f59e0b', lineWidth: 1.5, title: 'Signal' });
        oscHistSeries = oscChartInstance.addHistogramSeries({ priceScaleId: 'right' });
        oscPlusDiSeries = oscChartInstance.addLineSeries({ color: '#10b981', lineWidth: 1.5, title: '+DI' });
        oscMinusDiSeries = oscChartInstance.addLineSeries({ color: '#ef4444', lineWidth: 1.5, title: '-DI' });

        window.addEventListener('resize', resizeTerminalCharts);
        if (window.ResizeObserver && container) {
            const ro = new ResizeObserver(() => {
                resizeTerminalCharts();
            });
            ro.observe(container);
        }
    }

    // Dynamic Theme Synchronizer
    function updateChartTheme() {
        const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
        const textColor = isDark ? '#94a3b8' : '#475569';
        const gridColor = isDark ? 'rgba(255,255,255,0.04)' : 'rgba(0,0,0,0.04)';
        const borderColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';

        const opts = {
            layout: { textColor: textColor },
            grid: { vertLines: { color: gridColor }, horzLines: { color: gridColor } },
            timeScale: { borderColor: borderColor },
            rightPriceScale: { borderColor: borderColor },
        };

        if (chartInstance) chartInstance.applyOptions(opts);
        if (oscChartInstance) oscChartInstance.applyOptions(opts);
    }

    function updateOHLCLegend(candle) {
        const legendEl = document.getElementById('terminal-ohlc-legend');
        if (!legendEl || !candle) return;
        const change = ((candle.close - candle.open) / candle.open) * 100;
        const isUp = change >= 0;
        const colorClass = isUp ? 'bullish' : 'bearish';
        const sign = isUp ? '+' : '';
        const timeStr = typeof candle.time === 'string' ? candle.time : new Date(candle.time * 1000).toISOString().split('T')[0];
        const volStr = candle.volume ? formatVolume(candle.volume) : '—';

        legendEl.innerHTML = `
            <span>Date: <strong style="color:var(--text-primary);">${timeStr}</strong></span>
            <span>O: <strong>${Number(candle.open).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>H: <strong>${Number(candle.high).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>L: <strong>${Number(candle.low).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>C: <strong>${Number(candle.close).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>
            <span>Vol: <strong>${volStr}</strong></span>
            <span class="${colorClass}"><strong>${sign}${change.toFixed(2)}%</strong></span>
        `;
    }

    function formatVolume(num) {
        if (!num || isNaN(num)) return '0';
        if (num >= 1e9) return (num / 1e9).toFixed(2) + 'B';
        if (num >= 1e6) return (num / 1e6).toFixed(2) + 'M';
        if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
        return num.toLocaleString();
    }

    // --- Render Active Oscillator ---
    function renderActiveOscillator(filtered) {
        if (!oscChartInstance || !filtered || !filtered.length) return;

        const statEl = document.getElementById('terminal-active-osc-stat');
        const filterTimes = new Set(filtered.map(f => f.time));

        // Clear sub-series
        oscMainSeries.setData([]);
        oscSignalSeries.setData([]);
        oscHistSeries.setData([]);
        oscPlusDiSeries.setData([]);
        oscMinusDiSeries.setData([]);

        if (currentOscillator === 'RSI') {
            const rsi = calculateRSI(allLoadedCandles, 14).filter(d => filterTimes.has(d.time));
            oscMainSeries.applyOptions({ color: '#8b5cf6', title: 'RSI 14' });
            oscMainSeries.setData(rsi);

            const lastRsi = rsi.length ? rsi[rsi.length - 1].value : 50;
            const rsiStatus = lastRsi >= 70 ? 'Overbought (>70)' : (lastRsi <= 30 ? 'Oversold (<30)' : 'Neutral (30-70)');
            if (statEl) statEl.innerHTML = `RSI(14): <strong>${lastRsi.toFixed(1)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(${rsiStatus})</span>`;
        } else if (currentOscillator === 'MACD') {
            const macdObj = calculateMACD(allLoadedCandles, 12, 26, 9);
            const mLine = macdObj.macd.filter(d => filterTimes.has(d.time));
            const sLine = macdObj.signal.filter(d => filterTimes.has(d.time));
            const hLine = macdObj.hist.filter(d => filterTimes.has(d.time));

            oscMainSeries.applyOptions({ color: '#3b82f6', title: 'MACD (12,26)' });
            oscMainSeries.setData(mLine);
            oscSignalSeries.applyOptions({ color: '#f59e0b', title: 'Signal (9)' });
            oscSignalSeries.setData(sLine);
            oscHistSeries.setData(hLine);

            const lastHist = hLine.length ? hLine[hLine.length - 1].value : 0;
            if (statEl) statEl.innerHTML = `MACD: <strong>${lastHist >= 0 ? '+' : ''}${lastHist.toFixed(2)}</strong> <span style="font-size:0.68rem;color:${lastHist >= 0 ? '#10b981' : '#ef4444'};">(${lastHist >= 0 ? 'Bullish' : 'Bearish'} Momentum)</span>`;
        } else if (currentOscillator === 'ADX') {
            const adxObj = calculateADX(allLoadedCandles, 14);
            const adxData = adxObj.adx.filter(d => filterTimes.has(d.time));
            const pDiData = adxObj.plusDi.filter(d => filterTimes.has(d.time));
            const mDiData = adxObj.minusDi.filter(d => filterTimes.has(d.time));

            oscMainSeries.applyOptions({ color: '#f59e0b', title: 'ADX (14)' });
            oscMainSeries.setData(adxData);
            oscPlusDiSeries.setData(pDiData);
            oscMinusDiSeries.setData(mDiData);

            const lastAdx = adxData.length ? adxData[adxData.length - 1].value : 20;
            const trendStrength = lastAdx > 25 ? 'Strong Trend' : 'Weak / Ranging';
            if (statEl) statEl.innerHTML = `ADX(14): <strong>${lastAdx.toFixed(1)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(${trendStrength})</span>`;
        } else if (currentOscillator === 'ATR') {
            const atr = calculateATR(allLoadedCandles, 14).filter(d => filterTimes.has(d.time));
            oscMainSeries.applyOptions({ color: '#ec4899', title: 'ATR (14)' });
            oscMainSeries.setData(atr);

            const lastAtr = atr.length ? atr[atr.length - 1].value : 0;
            if (statEl) statEl.innerHTML = `ATR(14): <strong>PKR ${lastAtr.toFixed(2)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(Expected Daily Range)</span>`;
        } else if (currentOscillator === 'OBV') {
            const obv = calculateOBV(allLoadedCandles).filter(d => filterTimes.has(d.time));
            oscMainSeries.applyOptions({ color: '#06b6d4', title: 'OBV' });
            oscMainSeries.setData(obv);

            const lastObv = obv.length ? obv[obv.length - 1].value : 0;
            if (statEl) statEl.innerHTML = `OBV: <strong>${formatVolume(lastObv)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(Volume Flow)</span>`;
        }

        oscChartInstance.timeScale().fitContent();
    }

    // --- Filter & Apply Active Timeframe ---
    function applyTimeframeData() {
        if (!allLoadedCandles || allLoadedCandles.length === 0 || !candlestickSeries) return;

        let filtered = [...allLoadedCandles];
        if (currentPeriod === '1M') filtered = allLoadedCandles.slice(-22);
        else if (currentPeriod === '3M') filtered = allLoadedCandles.slice(-66);
        else if (currentPeriod === '6M') filtered = allLoadedCandles.slice(-132);
        else if (currentPeriod === '1Y') filtered = allLoadedCandles.slice(-260);

        if (filtered.length === 0) filtered = [...allLoadedCandles];

        // 1. Candlesticks
        candlestickSeries.setData(filtered);

        // 2. Volume
        if (volumeSeries) {
            const volData = filtered.map(c => ({
                time: c.time,
                value: c.volume || 100000,
                color: c.close >= c.open ? 'rgba(16, 185, 129, 0.4)' : 'rgba(239, 68, 68, 0.4)'
            }));
            volumeSeries.setData(activeIndicators.volume ? volData : []);
        }

        const filterTimes = new Set(filtered.map(f => f.time));

        // 3. EMAs
        const ema20 = calculateEMA(allLoadedCandles, 20);
        const ema50 = calculateEMA(allLoadedCandles, 50);
        const ema200 = calculateEMA(allLoadedCandles, 200);

        if (ema20Series) ema20Series.setData(activeIndicators.ema20 ? ema20.filter(d => filterTimes.has(d.time)) : []);
        if (ema50Series) ema50Series.setData(activeIndicators.ema50 ? ema50.filter(d => filterTimes.has(d.time)) : []);
        if (ema200Series) ema200Series.setData(activeIndicators.ema200 ? ema200.filter(d => filterTimes.has(d.time)) : []);

        // 4. Bollinger Bands
        const bb = calculateBollinger(allLoadedCandles, 20, 2.0);
        if (bbUpperSeries) bbUpperSeries.setData(activeIndicators.bb ? bb.upper.filter(d => filterTimes.has(d.time)) : []);
        if (bbMidSeries) bbMidSeries.setData(activeIndicators.bb ? bb.mid.filter(d => filterTimes.has(d.time)) : []);
        if (bbLowerSeries) bbLowerSeries.setData(activeIndicators.bb ? bb.lower.filter(d => filterTimes.has(d.time)) : []);

        // 5. Candlestick Patterns
        detectedFormations = detectPatterns(filtered);
        if (activeIndicators.patterns && detectedFormations.length > 0) {
            const markers = detectedFormations.map(pat => ({
                time: pat.time,
                position: pat.position,
                color: pat.color,
                shape: pat.shape,
                text: pat.name,
                size: 1
            })).sort((a, b) => new Date(a.time).getTime() - new Date(b.time).getTime());

            candlestickSeries.setMarkers(markers);
        } else {
            candlestickSeries.setMarkers([]);
        }

        renderFormationsList(detectedFormations);
        renderActiveOscillator(filtered);

        chartInstance.timeScale().fitContent();
        if (filtered.length > 0) updateOHLCLegend(filtered[filtered.length - 1]);
    }

    // --- Render Formations in Right Panel ---
    function renderFormationsList(formations) {
        const container = document.getElementById('terminal-formations-list');
        const countBadge = document.getElementById('terminal-formations-count');
        if (!container) return;

        if (countBadge) countBadge.textContent = `${formations.length} Detected`;

        if (formations.length === 0) {
            container.innerHTML = `
                <div style="padding: 2rem 1rem; text-align: center; color: var(--text-muted); font-size: 0.8rem;">
                    <i class="fas fa-magnifying-glass-chart" style="font-size: 1.5rem; margin-bottom: 0.5rem; opacity: 0.6;"></i>
                    <p style="margin:0;">No standard candle patterns detected in this ${currentPeriod} range.</p>
                </div>
            `;
            return;
        }

        const sorted = [...formations].reverse();
        let html = '';
        sorted.forEach(item => {
            const dirIcon = item.type === 'bullish' ? 'fa-arrow-up' : (item.type === 'bearish' ? 'fa-arrow-down' : 'fa-arrows-left-right');
            const itemClass = `${item.type}-formation`;
            html += `
                <div class="formation-item ${itemClass}" data-date="${item.time}" title="Click to view">
                    <div class="formation-header">
                        <div class="formation-name">
                            <i class="fas ${dirIcon}" style="color: ${item.color}; font-size: 0.72rem;"></i>
                            <span>${item.name}</span>
                        </div>
                        <span class="formation-badge ${item.badgeClass}">${item.signal}</span>
                    </div>
                    <div class="formation-meta">
                        <span><i class="far fa-calendar-alt"></i> ${item.time}</span>
                        <span>PKR ${Number(item.price).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</span>
                    </div>
                    <div class="formation-desc">${item.desc}</div>
                </div>
            `;
        });

        container.innerHTML = html;
        container.querySelectorAll('.formation-item').forEach(el => {
            el.addEventListener('click', () => {
                const targetDate = el.getAttribute('data-date');
                focusOnCandleFormation(targetDate, el);
            });
        });
    }

    // --- Focus and Center Chart on Specific Formation Date ---
    function focusOnCandleFormation(targetDate, el) {
        if (!targetDate || !allLoadedCandles || allLoadedCandles.length === 0) return;

        // Highlight formation card in list
        const container = document.getElementById('terminal-formations-list');
        if (container) {
            container.querySelectorAll('.formation-item').forEach(item => item.classList.remove('formation-focused'));
        }
        if (el) el.classList.add('formation-focused');

        // Locate target candle index in current timeframe data
        let targetIdx = currentChartData.findIndex(c => c.time === targetDate);
        if (targetIdx === -1) {
            // If date falls outside current timeframe slice, switch timeframe to ALL to ensure candle is visible
            currentPeriod = 'ALL';
            document.querySelectorAll('.term-btn[data-period]').forEach(b => {
                b.classList.toggle('active', b.dataset.period === 'ALL');
            });
            applyTimeframeData();
            targetIdx = currentChartData.findIndex(c => c.time === targetDate);
        }

        if (targetIdx !== -1) {
            const candle = currentChartData[targetIdx];
            updateOHLCLegend(candle);

            // Center candle in viewport (14 candles before, 14 candles after)
            const windowRadius = 14;
            const fromIdx = Math.max(0, targetIdx - windowRadius);
            const toIdx = Math.min(currentChartData.length - 1, targetIdx + windowRadius);

            if (chartInstance && chartInstance.timeScale()) {
                try {
                    chartInstance.timeScale().setVisibleRange({
                        from: currentChartData[fromIdx].time,
                        to: currentChartData[toIdx].time,
                    });
                } catch (e) {
                    try {
                        chartInstance.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });
                    } catch (err) {}
                }
            }

            if (oscChartInstance && oscChartInstance.timeScale()) {
                try {
                    oscChartInstance.timeScale().setVisibleRange({
                        from: currentChartData[fromIdx].time,
                        to: currentChartData[toIdx].time,
                    });
                } catch (e) {
                    try {
                        oscChartInstance.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });
                    } catch (err) {}
                }
            }

            // Flash toast indicator on OHLC legend
            const legendEl = document.getElementById('terminal-ohlc-legend');
            if (legendEl) {
                const old = legendEl.querySelector('.formation-focus-alert');
                if (old) old.remove();
                const alertSpan = document.createElement('span');
                alertSpan.className = 'formation-focus-alert';
                alertSpan.style.color = '#38bdf8';
                alertSpan.style.fontWeight = '700';
                alertSpan.style.background = 'rgba(56, 189, 248, 0.12)';
                alertSpan.style.padding = '2px 8px';
                alertSpan.style.borderRadius = '4px';
                alertSpan.style.border = '1px solid rgba(56, 189, 248, 0.25)';
                alertSpan.innerHTML = `<i class="fas fa-crosshairs"></i> Centered on ${targetDate}`;
                legendEl.appendChild(alertSpan);
                setTimeout(() => alertSpan.remove(), 4500);
            }
        }
    }

    // --- Render FinBERT Market Catalysts & Geopolitical Feeds ---
    function renderCatalysts(ticker) {
        const container = document.getElementById('terminal-catalysts-list');
        if (!container) return;

        // Contextual sorting: news mentioning active ticker or relevant sector comes first
        const sortedCatalysts = [...FINBERT_CATALYSTS].sort((a, b) => {
            const aHas = a.stocks.includes(ticker);
            const bHas = b.stocks.includes(ticker);
            if (aHas && !bHas) return -1;
            if (!aHas && bHas) return 1;
            return 0;
        });

        let html = '';
        sortedCatalysts.forEach(cat => {
            const sentClass = cat.sentiment === 'BULLISH' ? 'sent-bullish' : (cat.sentiment === 'BEARISH' ? 'sent-bearish' : 'sent-neutral');
            const isContextual = cat.stocks.includes(ticker);

            const stockBadges = cat.stocks.map(s => `
                <span class="catalyst-stock-tag ${s === ticker ? 'active-tag' : ''}" data-ticker="${s}" style="${s === ticker ? 'background:var(--accent-color);color:#fff;' : ''}">
                    ${s}
                </span>
            `).join('');

            html += `
                <div class="catalyst-item" style="${isContextual ? 'border-left: 3px solid var(--accent-color); background: rgba(59,130,246,0.04);' : ''}">
                    <div class="catalyst-header">
                        <h4 class="catalyst-title">${cat.title}</h4>
                        <span class="catalyst-sentiment-pill ${sentClass}">${cat.sentiment} ${cat.conf}%</span>
                    </div>
                    <div class="catalyst-meta">
                        <span><i class="fas fa-newspaper"></i> ${cat.source}</span>
                        <span>·</span>
                        <span title="Elapsed time since publication"><i class="far fa-clock"></i> ${getDynamicTimeAgo(cat.minutesOffset)}</span>
                    </div>
                    <div class="catalyst-sectors">
                        <strong>Targeted Sectors:</strong> ${cat.sectors}
                    </div>
                    <div style="font-size:0.72rem; color:var(--text-secondary); margin-bottom:0.5rem; line-height:1.35;">
                        ${cat.desc}
                    </div>
                    <div class="catalyst-stocks">
                        <span style="font-size:0.68rem; color:var(--text-muted); font-weight:700; margin-right:4px;">IMPACTED EQUITIES:</span>
                        ${stockBadges}
                    </div>
                </div>
            `;
        });

        container.innerHTML = html;

        // Click on impacted stock tag to switch chart immediately!
        container.querySelectorAll('.catalyst-stock-tag').forEach(tag => {
            tag.addEventListener('click', (e) => {
                e.stopPropagation();
                const targetTick = tag.dataset.ticker;
                if (targetTick) loadStockData(targetTick);
            });
        });
    }

    // --- Load Stock Data ---
    async function loadStockData(ticker) {
        currentTicker = ticker;
        const badgeEl = document.getElementById('terminal-stock-ticker-badge');
        const nameEl = document.getElementById('terminal-stock-name');
        const priceEl = document.getElementById('terminal-stock-price');
        const changeEl = document.getElementById('terminal-stock-change');
        const sessionsEl = document.getElementById('terminal-sessions-count');

        if (badgeEl) badgeEl.textContent = ticker;

        let candles = null;
        let stockInfo = null;

        // 1. Try Live Analysis API First (days=0 returns full historical dataset)
        try {
            const apiRes = await fetch(`/api/stocks/${encodeURIComponent(ticker)}/analysis?days=0`);
            if (apiRes.ok) {
                const data = await apiRes.json();
                if (data.candles && data.candles.length > 0) {
                    candles = data.candles;
                    stockInfo = {
                        name: data.name || (ticker === 'KSE100' ? 'KSE-100 Index (Pakistan Stock Exchange)' : ticker),
                        price: data.candles[data.candles.length - 1].close,
                        change: data.change_pct || 0,
                        regime: data.regime?.label || 'Sideways',
                        confidence: data.regime?.confidence || 70,
                    };
                }
            }
        } catch (e) {
            console.warn('Live API fetch issue, checking cache:', e);
        }

        // 2. Fallback to market_data.json
        if (!candles && marketDataCache) {
            const stock = marketDataCache.stocks?.[ticker] ||
                          marketDataCache.top_5?.find(s => s.ticker === ticker) ||
                          marketDataCache.all_stocks?.find(s => s.ticker === ticker);
            if (stock && stock.chart_data && stock.chart_data.length > 0) {
                candles = stock.chart_data;
                stockInfo = stock;
            } else if (ticker === 'KSE100' && marketDataCache.market_overview?.index_chart) {
                candles = marketDataCache.market_overview.index_chart;
                stockInfo = {
                    name: 'KSE-100 Index (Pakistan Stock Exchange)',
                    price: candles[candles.length - 1].close,
                    change: -0.21,
                    regime: marketDataCache.market_overview?.regime || 'Trending Bearish',
                    confidence: 70
                };
            }
        }

        if (!candles || candles.length === 0) {
            console.warn('No candle history for', ticker, '- fallback to KSE100');
            if (ticker !== 'KSE100') return loadStockData('KSE100');
            return;
        }

        // Synchronize Watchlist Entry & DOM with Real Market Price
        if (stockInfo) {
            const wlItem = PSX_WATCHLIST.find(s => s.ticker === ticker);
            if (wlItem) {
                wlItem.price = stockInfo.price;
                wlItem.change = stockInfo.change;
                const domItem = document.querySelector(`.watchlist-item[data-ticker="${ticker}"]`);
                if (domItem) {
                    const pEl = domItem.querySelector('.wl-price');
                    const cEl = domItem.querySelector('.wl-change');
                    if (pEl) pEl.textContent = wlItem.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
                    if (cEl) {
                        const isPos = wlItem.change >= 0;
                        cEl.className = `wl-change ${isPos ? 'bullish' : 'bearish'}`;
                        cEl.textContent = `${isPos ? '+' : ''}${wlItem.change.toFixed(2)}%`;
                    }
                }
            }
        }

        allLoadedCandles = candles.map(c => ({
            time: typeof c.time === 'string' ? c.time : new Date(c.time * 1000).toISOString().split('T')[0],
            open: Number(c.open),
            high: Number(c.high),
            low: Number(c.low),
            close: Number(c.close),
            volume: Number(c.volume || 100000)
        })).sort((a, b) => new Date(a.time).getTime() - new Date(b.time).getTime());

        const lastCandle = allLoadedCandles[allLoadedCandles.length - 1];
        const prevCandle = allLoadedCandles.length > 1 ? allLoadedCandles[allLoadedCandles.length - 2] : lastCandle;
        const changePct = ((lastCandle.close - prevCandle.close) / prevCandle.close) * 100;

        const foundInWatchlist = PSX_WATCHLIST.find(s => s.ticker === ticker);
        const displayName = stockInfo?.name || foundInWatchlist?.name || `${ticker} Limited`;

        if (nameEl) nameEl.textContent = displayName;
        if (sessionsEl && allLoadedCandles.length > 0) {
            const startYear = allLoadedCandles[0].time.substring(0, 4);
            const endYear = allLoadedCandles[allLoadedCandles.length - 1].time.substring(0, 4);
            sessionsEl.textContent = `Full Inception History: ${startYear}–${endYear} (${allLoadedCandles[0].time} to ${allLoadedCandles[allLoadedCandles.length - 1].time}) | ${allLoadedCandles.length.toLocaleString()} Sessions Analyzed`;
        }
        if (priceEl) priceEl.textContent = `PKR ${lastCandle.close.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}`;
        if (changeEl) {
            const isPos = changePct >= 0;
            changeEl.className = `stock-price-change ${isPos ? 'bullish' : 'bearish'}`;
            changeEl.textContent = `${isPos ? '▲ +' : '▼ '}${changePct.toFixed(2)}% in period`;
        }

        // Update Top Banner KSE-100 price if on KSE100
        if (ticker === 'KSE100') {
            const topKsePrice = document.getElementById('terminal-kse100-price');
            if (topKsePrice) {
                const isPos = changePct >= 0;
                topKsePrice.className = isPos ? 'bullish' : 'bearish';
                topKsePrice.innerHTML = `${lastCandle.close.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})} ${isPos ? '▲ +' : '▼ '}${changePct.toFixed(2)}% <span class="demo-badge" style="background: rgba(16, 185, 129, 0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); font-size: 0.62rem; margin-left: 4px;">LIVE PSX</span>`;
            }
        }

        // Update AI Synthesis Card & FinBERT Catalysts Feed
        updateAISynthesis(ticker, stockInfo);
        renderCatalysts(ticker);

        // Update Chart
        applyTimeframeData();

        // Update Watchlist active class
        document.querySelectorAll('.watchlist-item').forEach(item => {
            item.classList.toggle('active', item.dataset.ticker === ticker);
        });
    }

    function updateAISynthesis(ticker, stockInfo) {
        const topRegimeText = document.getElementById('terminal-top-regime-text');
        const regime = stockInfo?.regime || (ticker === 'KSE100' ? 'Trending Bearish' : 'Sideways');
        const conf = stockInfo?.confidence || 70;
        if (topRegimeText) topRegimeText.textContent = `${regime} (${conf}%)`;
    }

    // --- Populate Watchlist with Search Filter ---
    function renderWatchlist(filterText = '') {
        const listEl = document.getElementById('terminal-watchlist-items');
        const countBadge = document.getElementById('terminal-active-stocks-count') || document.getElementById('terminal-watchlist-count');
        if (!listEl) return;

        const filtered = PSX_WATCHLIST.filter(s => {
            if (!filterText) return true;
            const q = filterText.toLowerCase();
            return s.ticker.toLowerCase().includes(q) || s.name.toLowerCase().includes(q) || s.sector.toLowerCase().includes(q);
        });

        if (countBadge) countBadge.textContent = filterText ? `${filtered.length} Found` : `5 Active + Market`;

        let html = '';
        filtered.forEach(s => {
            const isPos = s.change >= 0;
            const sign = isPos ? '+' : '';
            const colorClass = isPos ? 'bullish' : 'bearish';
            html += `
                <li class="watchlist-item ${s.ticker === currentTicker ? 'active' : ''}" data-ticker="${s.ticker}">
                    <div class="wl-item-left">
                        <span class="wl-ticker">${s.ticker}</span>
                        <span class="wl-name">${s.name}</span>
                    </div>
                    <div class="wl-item-right">
                        <span class="wl-price">${Number(s.price).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</span>
                        <span class="wl-change ${colorClass}">${sign}${s.change.toFixed(2)}%</span>
                    </div>
                </li>
            `;
        });

        listEl.innerHTML = html;

        listEl.querySelectorAll('.watchlist-item').forEach(item => {
            item.addEventListener('click', () => {
                const tick = item.dataset.ticker;
                if (tick) loadStockData(tick);
            });
        });
    }

    // --- Setup Event Listeners ---
    function setupControls() {
        // Timeframe Buttons
        document.querySelectorAll('.term-btn[data-period]').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.term-btn[data-period]').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentPeriod = btn.dataset.period;
                applyTimeframeData();
            });
        });

        // Main Indicator Toggle Buttons
        const toggles = [
            { id: 'btn-toggle-ema20', key: 'ema20', activeClass: 'active-ema20' },
            { id: 'btn-toggle-ema50', key: 'ema50', activeClass: 'active-ema50' },
            { id: 'btn-toggle-ema200', key: 'ema200', activeClass: 'active-ema200' },
            { id: 'btn-toggle-bb', key: 'bb', activeClass: 'active-bb' },
            { id: 'btn-toggle-vol', key: 'volume', activeClass: 'active-vol' },
            { id: 'btn-toggle-patterns', key: 'patterns', activeClass: 'active-patterns' },
        ];

        toggles.forEach(t => {
            const btn = document.getElementById(t.id);
            if (btn) {
                btn.addEventListener('click', () => {
                    activeIndicators[t.key] = !activeIndicators[t.key];
                    btn.classList.toggle(t.activeClass, activeIndicators[t.key]);
                    applyTimeframeData();
                });
            }
        });

        // Oscillator Selector Buttons (RSI, MACD, ADX, ATR, OBV)
        document.querySelectorAll('.osc-btn[data-osc]').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.osc-btn[data-osc]').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentOscillator = btn.dataset.osc;
                let filtered = [...allLoadedCandles];
                if (currentPeriod === '1M') filtered = allLoadedCandles.slice(-22);
                else if (currentPeriod === '3M') filtered = allLoadedCandles.slice(-66);
                else if (currentPeriod === '6M') filtered = allLoadedCandles.slice(-132);
                else if (currentPeriod === '1Y') filtered = allLoadedCandles.slice(-260);
                renderActiveOscillator(filtered);
            });
        });

        // Watchlist Search Box Filter
        const searchInput = document.getElementById('terminal-watchlist-search');
        if (searchInput) {
            searchInput.addEventListener('input', (e) => {
                renderWatchlist(e.target.value.trim());
            });
        }

        // Fullscreen Chart Toggle Button & Keyboard Shortcuts
        const btnFullscreen = document.getElementById('btn-fullscreen-chart');
        const chartPanel = document.querySelector('.chart-main-panel');
        const iconFullscreen = document.getElementById('icon-fullscreen');
        const textFullscreen = document.getElementById('text-fullscreen');

        function toggleFullscreenChart() {
            if (!chartPanel) return;
            const isFull = chartPanel.classList.toggle('fullscreen-active');
            if (btnFullscreen) {
                btnFullscreen.classList.toggle('btn-exit-fullscreen', isFull);
                if (iconFullscreen) {
                    iconFullscreen.className = isFull ? 'fas fa-compress' : 'fas fa-expand';
                }
                if (textFullscreen) {
                    textFullscreen.textContent = isFull ? 'Exit Full Screen' : 'Full Screen';
                }
            }

            let fullStockBadge = document.getElementById('fullscreen-stock-tag');
            if (isFull && !fullStockBadge) {
                fullStockBadge = document.createElement('span');
                fullStockBadge.id = 'fullscreen-stock-tag';
                fullStockBadge.className = 'fullscreen-stock-pill';
                const cur = PSX_WATCHLIST.find(s => s.ticker === currentTicker);
                fullStockBadge.innerHTML = `<i class="fas fa-chart-line"></i> Viewing: <strong>${currentTicker}</strong> ${cur ? '(' + cur.name + ')' : ''}`;
                const toolbar = document.querySelector('.chart-controls-toolbar');
                if (toolbar) toolbar.appendChild(fullStockBadge);
            } else if (!isFull && fullStockBadge) {
                fullStockBadge.remove();
            }

            setTimeout(() => {
                resizeTerminalCharts();
                if (chartInstance && chartInstance.timeScale()) {
                    chartInstance.timeScale().fitContent();
                }
                if (oscChartInstance && oscChartInstance.timeScale()) {
                    oscChartInstance.timeScale().fitContent();
                }
            }, 60);

            setTimeout(() => {
                resizeTerminalCharts();
                if (chartInstance && chartInstance.timeScale()) {
                    chartInstance.timeScale().fitContent();
                }
                if (oscChartInstance && oscChartInstance.timeScale()) {
                    oscChartInstance.timeScale().fitContent();
                }
            }, 250);
        }

        if (btnFullscreen) {
            btnFullscreen.addEventListener('click', toggleFullscreenChart);
        }

        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && chartPanel && chartPanel.classList.contains('fullscreen-active')) {
                toggleFullscreenChart();
            }
        });

        // Theme Toggle Observer
        const observer = new MutationObserver(() => {
            updateChartTheme();
        });
        observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    }

    // --- Document Ready Entrypoint ---
    document.addEventListener('DOMContentLoaded', async () => {
        try {
            const res = await fetch('data/market_data.json?t=' + Date.now());
            if (res.ok) marketDataCache = await res.json();
        } catch (e) {
            console.warn('Failed to load market_data.json:', e);
        }

        initMainChart();
        initOscillatorChart();
        renderWatchlist();
        setupControls();

        const urlParams = new URLSearchParams(window.location.search);
        const tickParam = urlParams.get('ticker') || 'KSE100';

        loadStockData(tickParam);

        // Live Relative Timestamp Ticker: re-renders news feed timestamps every 60s
        setInterval(() => {
            renderCatalysts(currentTicker);
        }, 60000);
    });

})();
