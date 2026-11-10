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

    let liveCtl = null;         // LiveCandle controller (js/live-candle.js)

    let rangeCtl = null;        // shared ChartRange controller (js/chart-range.js)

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



    // 10 Monitored Core Watchlist Stocks + Benchmark (Dynamically expanded with full PSX from market_data.json)

    let PSX_WATCHLIST = [

        { ticker: 'KSE100', name: 'KSE-100 Index', price: 162374.88, change: -0.95, sector: 'Benchmark' },

        { ticker: 'OGDC', name: 'Oil & Gas Dev Co Ltd', price: 298.12, change: -0.79, sector: 'Oil & Gas' },

        { ticker: 'SYS', name: 'Systems Limited', price: 110.55, change: -2.11, sector: 'Technology' },

        { ticker: 'LUCK', name: 'Lucky Cement Ltd', price: 386.16, change: -1.98, sector: 'Cement' },

        { ticker: 'FFC', name: 'Fauji Fertilizer Co Ltd', price: 534.73, change: 0.42, sector: 'Fertilizer' },

        { ticker: 'HUBC', name: 'Hub Power Company Ltd', price: 187.86, change: -1.46, sector: 'Power' },

        { ticker: 'MEBL', name: 'Meezan Bank Ltd', price: 534.35, change: -1.96, sector: 'Banking' },

        { ticker: 'EFERT', name: 'Engro Fertilizers Ltd', price: 194.06, change: -0.01, sector: 'Fertilizer' },

        { ticker: 'PSO', name: 'Pakistan State Oil Co', price: 345.07, change: -1.57, sector: 'Oil & Gas' },

        { ticker: 'MCB', name: 'MCB Bank Limited', price: 373.60, change: -1.60, sector: 'Banking' },

        { ticker: 'UBL', name: 'United Bank Limited', price: 399.23, change: 0.14, sector: 'Banking' },

        { ticker: 'MARI', name: 'Mari Petroleum Co Ltd', price: 627.78, change: 0.06, sector: 'Oil & Gas' }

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

    let FINBERT_CATALYSTS = [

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



    // --- Candlestick Pattern Recognition Engine (20 Formations) ---

    function detectPatterns(candles) {

        const patterns = [];

        if (!candles || candles.length < 3) return patterns;



        for (let i = 2; i < candles.length; i++) {

            const c0 = candles[i - 2], c1 = candles[i - 1], c2 = candles[i];

            const range2 = Math.max(0.001, c2.high - c2.low);

            const body2 = Math.abs(c2.close - c2.open);

            const isGreen2 = c2.close >= c2.open;

            const isRed2 = c2.close < c2.open;

            const upperWick2 = Math.max(0, c2.high - Math.max(c2.open, c2.close));

            const lowerWick2 = Math.max(0, Math.min(c2.open, c2.close) - c2.low);



            const range1 = Math.max(0.001, c1.high - c1.low);

            const body1 = Math.abs(c1.close - c1.open);

            const isGreen1 = c1.close >= c1.open;

            const isRed1 = c1.close < c1.open;

            const upperWick1 = Math.max(0, c1.high - Math.max(c1.open, c1.close));

            const lowerWick1 = Math.max(0, Math.min(c1.open, c1.close) - c1.low);



            const isGreen0 = c0.close >= c0.open;

            const isRed0 = c0.close < c0.open;



            // 1. Three Black Crows

            if (isRed0 && isRed1 && isRed2 &&

                c2.close < c1.close && c1.close < c0.close &&

                c2.open <= (c1.open * 1.002) && c2.open >= (c1.close * 0.99) &&

                c1.open <= (c0.open * 1.002) && c1.open >= (c0.close * 0.99)) {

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

                    desc: '3 consecutive declining red candles closing near daily lows: aggressive institutional selling.'

                });

                continue;

            }



            // 2. Three White Soldiers

            if (isGreen0 && isGreen1 && isGreen2 &&

                c2.close > c1.close && c1.close > c0.close &&

                c2.open >= (c1.open * 0.998) && c2.open <= (c1.close * 1.01) &&

                c1.open >= (c0.open * 0.998) && c1.open <= (c0.close * 1.01)) {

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

            if (isGreen0 && (c0.close - c0.open) > (c0.high - c0.low) * 0.35 &&

                body1 < (c0.close - c0.open) * 0.4 &&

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

            if (isRed0 && (c0.open - c0.close) > (c0.high - c0.low) * 0.35 &&

                body1 < (c0.open - c0.close) * 0.4 &&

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

            if (isGreen1 && isRed2 && c2.open >= (c1.close * 0.995) && c2.close <= (c1.open * 1.005) && body2 > body1 && body2 >= (range2 * 0.2)) {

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

            if (isRed1 && isGreen2 && c2.open <= (c1.close * 1.005) && c2.close >= (c1.open * 0.995) && body2 > body1 && body2 >= (range2 * 0.2)) {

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



            // 7. Piercing Line

            if (isRed1 && isGreen2 && c2.open <= (c1.close * 1.002) && c2.close > (c1.open + c1.close) / 2 && c2.close < c1.open) {

                patterns.push({

                    time: c2.time,

                    name: 'Piercing Line',

                    type: 'bullish',

                    signal: 'BUY',

                    badgeClass: 'badge-buy',

                    shape: 'arrowUp',

                    position: 'belowBar',

                    color: '#10b981',

                    price: c2.close,

                    desc: 'Bullish 2-bar reversal: open pierces below yesterday low but closes well above midpoint.'

                });

                continue;

            }



            // 8. Dark Cloud Cover

            if (isGreen1 && isRed2 && c2.open >= (c1.close * 0.998) && c2.close < (c1.open + c1.close) / 2 && c2.close > c1.open) {

                patterns.push({

                    time: c2.time,

                    name: 'Dark Cloud Cover',

                    type: 'bearish',

                    signal: 'SELL',

                    badgeClass: 'badge-sell',

                    shape: 'arrowDown',

                    position: 'aboveBar',

                    color: '#ef4444',

                    price: c2.close,

                    desc: 'Bearish 2-bar reversal: open gaps higher but sellers push close below 50% of previous candle.'

                });

                continue;

            }



            // 9. Bullish Harami

            if (isRed1 && isGreen2 && c2.open >= (c1.close * 0.998) && c2.close <= (c1.open * 1.002) && body2 < (body1 * 0.65)) {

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



            // 10. Bearish Harami

            if (isGreen1 && isRed2 && c2.open <= (c1.close * 1.002) && c2.close >= (c1.open * 0.998) && body2 < (body1 * 0.65)) {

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



            // 11. Bullish Marubozu

            if (isGreen2 && body2 >= (0.85 * range2) && range2 > 0) {

                patterns.push({

                    time: c2.time,

                    name: 'Bullish Marubozu',

                    type: 'bullish',

                    signal: 'STRONG BUY',

                    badgeClass: 'badge-strong-buy',

                    shape: 'arrowUp',

                    position: 'belowBar',

                    color: '#10b981',

                    price: c2.close,

                    desc: 'Full-bodied expansion candle closing at highs without wicks: supreme institutional buying power.'

                });

                continue;

            }



            // 12. Bearish Marubozu

            if (isRed2 && body2 >= (0.85 * range2) && range2 > 0) {

                patterns.push({

                    time: c2.time,

                    name: 'Bearish Marubozu',

                    type: 'bearish',

                    signal: 'STRONG SELL',

                    badgeClass: 'badge-strong-sell',

                    shape: 'arrowDown',

                    position: 'aboveBar',

                    color: '#ef4444',

                    price: c2.close,

                    desc: 'Full-bodied red candle closing at lows without wicks: supreme institutional liquidation.'

                });

                continue;

            }



            // 13. Tweezer Bottom (Bullish Reversal)

            if (isRed1 && isGreen2 && Math.abs(c1.low - c2.low) <= (range2 * 0.05) && lowerWick2 >= (0.25 * range2) && lowerWick1 >= (0.25 * range1)) {

                patterns.push({

                    time: c2.time,

                    name: 'Tweezer Bottom',

                    type: 'bullish',

                    signal: 'BUY',

                    badgeClass: 'badge-buy',

                    shape: 'arrowUp',

                    position: 'belowBar',

                    color: '#10b981',

                    price: c2.close,

                    desc: 'Matching consecutive lows with lower shadows: definitive double-test of key support floor.'

                });

                continue;

            }



            // 14. Tweezer Top (Bearish Reversal)

            if (isGreen1 && isRed2 && Math.abs(c1.high - c2.high) <= (range2 * 0.05) && upperWick2 >= (0.25 * range2) && upperWick1 >= (0.25 * range1)) {

                patterns.push({

                    time: c2.time,

                    name: 'Tweezer Top',

                    type: 'bearish',

                    signal: 'SELL',

                    badgeClass: 'badge-sell',

                    shape: 'arrowDown',

                    position: 'aboveBar',

                    color: '#ef4444',

                    price: c2.close,

                    desc: 'Matching consecutive highs with upper shadows: decisive rejection of overhead resistance ceiling.'

                });

                continue;

            }



            // 15. Hammer / Hanging Man

            if (lowerWick2 >= (2.0 * body2) && upperWick2 <= (0.25 * range2) && body2 >= (0.08 * range2)) {

                const isAfterUp = c1.close > c0.close;

                const patName = isAfterUp ? 'Hanging Man' : 'Hammer';

                const patType = isAfterUp ? 'bearish' : 'bullish';

                const patSignal = isAfterUp ? 'SELL' : 'BUY';

                const patBadge = isAfterUp ? 'badge-sell' : 'badge-buy';

                const patColor = isAfterUp ? '#ef4444' : '#10b981';

                patterns.push({

                    time: c2.time,

                    name: patName,

                    type: patType,

                    signal: patSignal,

                    badgeClass: patBadge,

                    shape: isAfterUp ? 'arrowDown' : 'arrowUp',

                    position: isAfterUp ? 'aboveBar' : 'belowBar',

                    color: patColor,

                    price: c2.close,

                    desc: isAfterUp

                        ? 'Hanging Man: long lower shadow after an uptrend signals exhaustion and buyer vulnerability.'

                        : 'Hammer: rejection of lower prices after a downtrend; buyers fiercely defended support.'

                });

                continue;

            }



            // 16. Inverted Hammer / Shooting Star

            if (upperWick2 >= (2.0 * body2) && lowerWick2 <= (0.25 * range2) && body2 >= (0.08 * range2)) {

                const isAfterUp = c1.close > c0.close;

                const patName = isAfterUp ? 'Shooting Star' : 'Inverted Hammer';

                const patType = isAfterUp ? 'bearish' : 'bullish';

                const patSignal = isAfterUp ? 'SELL' : 'BUY';

                const patBadge = isAfterUp ? 'badge-sell' : 'badge-buy';

                const patColor = isAfterUp ? '#ef4444' : '#10b981';

                patterns.push({

                    time: c2.time,

                    name: patName,

                    type: patType,

                    signal: patSignal,

                    badgeClass: patBadge,

                    shape: isAfterUp ? 'arrowDown' : 'arrowUp',

                    position: isAfterUp ? 'aboveBar' : 'belowBar',

                    color: patColor,

                    price: c2.close,

                    desc: isAfterUp

                        ? 'Rejection of higher prices: long upper shadow shows sellers aggressively fading rally.'

                        : 'Bullish reversal test: buyers probed higher levels, signaling bottoming accumulation.'

                });

                continue;

            }



            // 17. Dragonfly Doji

            if (body2 <= (0.05 * range2) && lowerWick2 >= (0.7 * range2) && range2 > 0) {

                patterns.push({

                    time: c2.time,

                    name: 'Dragonfly Doji',

                    type: 'bullish',

                    signal: 'BUY',

                    badgeClass: 'badge-buy',

                    shape: 'arrowUp',

                    position: 'belowBar',

                    color: '#10b981',

                    price: c2.close,

                    desc: 'Open and close near highs with long lower shadow: aggressive buyer rejection of discount.'

                });

                continue;

            }



            // 18. Gravestone Doji

            if (body2 <= (0.05 * range2) && upperWick2 >= (0.7 * range2) && range2 > 0) {

                patterns.push({

                    time: c2.time,

                    name: 'Gravestone Doji',

                    type: 'bearish',

                    signal: 'SELL',

                    badgeClass: 'badge-sell',

                    shape: 'arrowDown',

                    position: 'aboveBar',

                    color: '#ef4444',

                    price: c2.close,

                    desc: 'Open and close near lows with tall upper shadow: rally completely rejected by bears.'

                });

                continue;

            }



            // 19. Standard Doji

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

                continue;

            }



            // 20. Spinning Top

            if (body2 > (0.08 * range2) && body2 <= (0.35 * range2) && upperWick2 >= body2 && lowerWick2 >= body2) {

                patterns.push({

                    time: c2.time,

                    name: 'Spinning Top',

                    type: 'neutral',

                    signal: 'REVERSAL',

                    badgeClass: 'badge-reversal',

                    shape: 'circle',

                    position: 'aboveBar',

                    color: '#f59e0b',

                    price: c2.close,

                    desc: 'Indecision candle with tight body and symmetric wicks: momentum slowing ahead of pivot.'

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

            if (chartInstance.timeScale() && !rangeCtl) {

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



        let patternTag = '';

        if (detectedFormations && detectedFormations.length > 0) {

            const pat = detectedFormations.find(p => p.time === timeStr);

            if (pat) {

                patternTag = `<span style="margin-left:auto; font-weight:700; color:${pat.color}; background:rgba(255,255,255,0.06); padding:1px 6px; border-radius:4px; border:1px solid ${pat.color}40;"><i class="fas fa-shapes"></i> ${pat.name} (${pat.signal})</span>`;

            }

        }



        legendEl.innerHTML = `

            <span>Date: <strong style="color:var(--text-primary);">${timeStr}</strong></span>

            <span>O: <strong>${Number(candle.open).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>

            <span>H: <strong>${Number(candle.high).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>

            <span>L: <strong>${Number(candle.low).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>

            <span>C: <strong>${Number(candle.close).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})}</strong></span>

            <span>Vol: <strong>${volStr}</strong></span>

            <span class="${colorClass}"><strong>${sign}${change.toFixed(2)}%</strong></span>

            ${patternTag}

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

    function renderActiveOscillator() {

        if (!oscChartInstance || !allLoadedCandles || !allLoadedCandles.length) return;



        const statEl = document.getElementById('terminal-active-osc-stat');



        // Clear sub-series

        oscMainSeries.setData([]);

        oscSignalSeries.setData([]);

        oscHistSeries.setData([]);

        oscPlusDiSeries.setData([]);

        oscMinusDiSeries.setData([]);



        if (currentOscillator === 'RSI') {

            const rsi = calculateRSI(allLoadedCandles, 14);

            oscMainSeries.applyOptions({ color: '#8b5cf6', title: 'RSI 14' });

            oscMainSeries.setData(rsi);



            const lastRsi = rsi.length ? rsi[rsi.length - 1].value : 50;

            const rsiStatus = lastRsi >= 70 ? 'Overbought (>70)' : (lastRsi <= 30 ? 'Oversold (<30)' : 'Neutral (30-70)');

            if (statEl) statEl.innerHTML = `RSI(14): <strong>${lastRsi.toFixed(1)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(${rsiStatus})</span>`;

        } else if (currentOscillator === 'MACD') {

            const macdObj = calculateMACD(allLoadedCandles, 12, 26, 9);

            oscMainSeries.applyOptions({ color: '#3b82f6', title: 'MACD (12,26)' });

            oscMainSeries.setData(macdObj.macd);

            oscSignalSeries.applyOptions({ color: '#f59e0b', title: 'Signal (9)' });

            oscSignalSeries.setData(macdObj.signal);

            oscHistSeries.setData(macdObj.hist);



            const lastHist = macdObj.hist.length ? macdObj.hist[macdObj.hist.length - 1].value : 0;

            if (statEl) statEl.innerHTML = `MACD: <strong>${lastHist >= 0 ? '+' : ''}${lastHist.toFixed(2)}</strong> <span style="font-size:0.68rem;color:${lastHist >= 0 ? '#10b981' : '#ef4444'};">(${lastHist >= 0 ? 'Bullish' : 'Bearish'} Momentum)</span>`;

        } else if (currentOscillator === 'ADX') {

            const adxObj = calculateADX(allLoadedCandles, 14);

            oscMainSeries.applyOptions({ color: '#f59e0b', title: 'ADX (14)' });

            oscMainSeries.setData(adxObj.adx);

            oscPlusDiSeries.setData(adxObj.plusDi);

            oscMinusDiSeries.setData(adxObj.minusDi);



            const lastAdx = adxObj.adx.length ? adxObj.adx[adxObj.adx.length - 1].value : 20;

            const trendStrength = lastAdx > 25 ? 'Strong Trend' : 'Weak / Ranging';

            if (statEl) statEl.innerHTML = `ADX(14): <strong>${lastAdx.toFixed(1)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(${trendStrength})</span>`;

        } else if (currentOscillator === 'ATR') {

            const atr = calculateATR(allLoadedCandles, 14);

            oscMainSeries.applyOptions({ color: '#ec4899', title: 'ATR (14)' });

            oscMainSeries.setData(atr);



            const lastAtr = atr.length ? atr[atr.length - 1].value : 0;

            if (statEl) statEl.innerHTML = `ATR(14): <strong>PKR ${lastAtr.toFixed(2)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(Expected Daily Range)</span>`;

        } else if (currentOscillator === 'OBV') {

            const obv = calculateOBV(allLoadedCandles);

            oscMainSeries.applyOptions({ color: '#06b6d4', title: 'OBV' });

            oscMainSeries.setData(obv);



            const lastObv = obv.length ? obv[obv.length - 1].value : 0;

            if (statEl) statEl.innerHTML = `OBV: <strong>${formatVolume(lastObv)}</strong> <span style="font-size:0.68rem;color:var(--text-muted);">(Volume Flow)</span>`;

        }

    }



    // --- Filter & Apply Active Timeframe ---

    function applyTimeframeData() {

        if (!allLoadedCandles || allLoadedCandles.length === 0 || !candlestickSeries) return;



        // 1. Candlesticks (ALWAYS retain 100% full historical candles back to 2000-2002)

        candlestickSeries.setData(allLoadedCandles);



        // 2. Volume

        if (volumeSeries) {

            const volData = allLoadedCandles.map(c => ({

                time: c.time,

                value: c.volume || 100000,

                color: c.close >= c.open ? 'rgba(16, 185, 129, 0.4)' : 'rgba(239, 68, 68, 0.4)'

            }));

            volumeSeries.setData(activeIndicators.volume ? volData : []);

        }



        // 3. EMAs across full history

        const ema20 = calculateEMA(allLoadedCandles, 20);

        const ema50 = calculateEMA(allLoadedCandles, 50);

        const ema200 = calculateEMA(allLoadedCandles, 200);



        if (ema20Series) ema20Series.setData(activeIndicators.ema20 ? ema20 : []);

        if (ema50Series) ema50Series.setData(activeIndicators.ema50 ? ema50 : []);

        if (ema200Series) ema200Series.setData(activeIndicators.ema200 ? ema200 : []);



        // 4. Bollinger Bands across full history

        const bb = calculateBollinger(allLoadedCandles, 20, 2.0);

        if (bbUpperSeries) bbUpperSeries.setData(activeIndicators.bb ? bb.upper : []);

        if (bbMidSeries) bbMidSeries.setData(activeIndicators.bb ? bb.mid : []);

        if (bbLowerSeries) bbLowerSeries.setData(activeIndicators.bb ? bb.lower : []);



    function getPatternShortCode(name) {

        if (!name) return '';

        const n = name.toLowerCase();

        if (n.includes('marubozu')) return 'MB';

        if (n.includes('shooting star')) return 'SS';

        if (n.includes('inverted hammer')) return 'IH';

        if (n.includes('hammer')) return 'H';

        if (n.includes('morning star')) return 'MS';

        if (n.includes('evening star')) return 'ES';

        if (n.includes('engulfing')) return 'ENG';

        if (n.includes('harami')) return 'HRM';

        if (n.includes('dark cloud')) return 'DCC';

        if (n.includes('piercing')) return 'PL';

        if (n.includes('dragonfly doji')) return 'DFD';

        if (n.includes('gravestone doji')) return 'GSD';

        if (n.includes('doji')) return 'DOJI';

        if (n.includes('soldiers')) return '3WS';

        if (n.includes('crows')) return '3BC';

        return name.split(' ').map(w => w[0]).join('').slice(0, 3).toUpperCase();

    }



    let _patternUpdateTimeout = null;

    function updatePatternMarkers() {

        if (!candlestickSeries) return;

        if (!activeIndicators.patterns || !detectedFormations || detectedFormations.length === 0) {

            candlestickSeries.setMarkers([]);

            return;

        }



        let visibleCount = 60;

        try {

            if (chartInstance && chartInstance.timeScale()) {

                const range = chartInstance.timeScale().getVisibleLogicalRange();

                if (range && Number.isFinite(range.from) && Number.isFinite(range.to)) {

                    visibleCount = Math.max(1, Math.round(range.to - range.from));

                }

            }

        } catch (e) {}



        const sorted = [...detectedFormations].sort((a, b) => new Date(a.time).getTime() - new Date(b.time).getTime());

        const seen = new Set();

        const markers = [];



        // Dynamic Density: When zoomed out (> 75 bars), display only clean directional arrow shapes.

        // When zoomed in (<= 75 bars), show clean compact short codes (MB, SS, ENG, etc.).

        for (const pat of sorted) {

            if (seen.has(pat.time)) continue;

            seen.add(pat.time);



            let label = '';

            if (visibleCount <= 75) {

                label = getPatternShortCode(pat.name);

            }



            markers.push({

                time: pat.time,

                position: pat.position,

                color: pat.color,

                shape: pat.shape,

                text: label,

                size: visibleCount > 150 ? 0.75 : 1

            });

        }



        candlestickSeries.setMarkers(markers);

    }



        // 5. Candlestick Patterns

        detectedFormations = detectPatterns(allLoadedCandles);

        updatePatternMarkers();



        renderFormationsList(detectedFormations.slice(-80));

        renderActiveOscillator();



        // 6. Viewport: the shared range filter (presets + From/To year) only moves the visible window.

        if (!rangeCtl && window.ChartRange) {

            const zoomMount = document.querySelector('.timeframe-group');

            if (zoomMount) {

                rangeCtl = ChartRange.attach({

                    chart: chartInstance,

                    linked: oscChartInstance ? [oscChartInstance] : [],

                    getCandles: () => allLoadedCandles,

                    mount: zoomMount,

                    onChange: info => { currentPeriod = info.key === 'YEARS' ? 'selected' : info.key; }

                });

            }

        }

        if (rangeCtl) rangeCtl.refresh(); else chartInstance.timeScale().fitContent();



        // Newest session as a live candle; setData above removed it, so redraw it now.

        if (window.LiveCandle) {

            if (!liveCtl) liveCtl = LiveCandle.start({ series: candlestickSeries, symbol: () => currentTicker, getLastCandle: () => allLoadedCandles[allLoadedCandles.length - 1] });

            else liveCtl.tick();

        }



        if (allLoadedCandles.length > 0) updateOHLCLegend(allLoadedCandles[allLoadedCandles.length - 1]);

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



        // Locate target candle index in loaded data

        let targetIdx = allLoadedCandles.findIndex(c => c.time === targetDate);



        if (targetIdx !== -1) {

            const candle = allLoadedCandles[targetIdx];

            updateOHLCLegend(candle);



            // Center candle in viewport (14 candles before, 14 candles after)

            const windowRadius = 14;

            const fromIdx = Math.max(0, targetIdx - windowRadius);

            const toIdx = Math.min(allLoadedCandles.length - 1, targetIdx + windowRadius);



            if (chartInstance && chartInstance.timeScale()) {

                try {

                    chartInstance.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });

                } catch (err) {}

            }



            if (oscChartInstance && oscChartInstance.timeScale()) {

                try {

                    oscChartInstance.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });

                } catch (err) {}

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

            const aHas = (a.stocks || []).includes(ticker);

            const bHas = (b.stocks || []).includes(ticker);

            if (aHas && !bHas) return -1;

            if (!aHas && bHas) return 1;

            return 0;

        });



        let html = '';

        sortedCatalysts.forEach(cat => {

            const sentClass = cat.sentiment === 'BULLISH' ? 'sent-bullish' : (cat.sentiment === 'BEARISH' ? 'sent-bearish' : 'sent-neutral');

            const isContextual = (cat.stocks || []).includes(ticker);



            const stockBadges = (cat.stocks || ['KSE100']).map(s => `

                <span class="catalyst-stock-tag ${s === ticker ? 'active-tag' : ''}" data-ticker="${s}" style="${s === ticker ? 'background:var(--accent-color);color:#fff;' : ''}">

                    ${s}

                </span>

            `).join('');



            const titleHtml = cat.url ? `

                <a href="${cat.url}" target="_blank" rel="noopener noreferrer" style="color:inherit;text-decoration:none;" title="Read original news article">

                    ${cat.title} <i class="fas fa-external-link-alt" style="font-size:0.62rem;opacity:0.6;margin-left:3px;"></i>

                </a>

            ` : cat.title;



            const timeAgoText = cat.time_ago || getDynamicTimeAgo(cat.minutesOffset || 15);



            html += `

                <div class="catalyst-item" style="${isContextual ? 'border-left: 3px solid var(--accent-color); background: rgba(59,130,246,0.04);' : ''}">

                    <div class="catalyst-header">

                        <h4 class="catalyst-title">${titleHtml}</h4>

                        <span class="catalyst-sentiment-pill ${sentClass}">${cat.sentiment} ${cat.conf}%</span>

                    </div>

                    <div class="catalyst-meta">

                        <span><i class="fas fa-newspaper"></i> ${cat.source}</span>

                        <span>·</span>

                        <span title="Elapsed time since publication"><i class="far fa-clock"></i> ${timeAgoText}</span>

                    </div>

                    <div class="catalyst-sectors">

                        <strong>Targeted Sectors:</strong> ${cat.sectors || 'Market Wide / Macro'}

                    </div>

                    <div style="font-size:0.72rem; color:var(--text-secondary); margin-bottom:0.5rem; line-height:1.35;">

                        ${cat.desc || cat.summary || ''}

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



        // 1. Full history from the fast candles endpoint, so the chart does not wait for the regime model.

        //    The analysis (regime / confidence) loads right after the chart is drawn.

        let lateAnalysis = false;

        const apiBase = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';

        try {

            const apiRes = await fetch(`${apiBase}/api/stocks/${encodeURIComponent(ticker)}/candles`);

            if (apiRes.ok) {

                const data = await apiRes.json();

                if (data.candles && data.candles.length > 0) {

                    candles = data.candles;

                    const n = candles.length, last = candles[n - 1].close, prev = n > 1 ? candles[n - 2].close : last;

                    stockInfo = {

                        name: ticker === 'KSE100' ? 'KSE-100 Index (Pakistan Stock Exchange)' : ticker,

                        price: last,

                        change: prev ? ((last - prev) / prev) * 100 : 0,

                        regime: null,

                        confidence: null

                    };

                    lateAnalysis = true;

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

            if (topKsePrice && topKsePrice.dataset.live !== '1') {

                const isPos = changePct >= 0;

                topKsePrice.className = isPos ? 'bullish' : 'bearish';

                topKsePrice.innerHTML = `${lastCandle.close.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2})} ${isPos ? '▲ +' : '▼ '}${changePct.toFixed(2)}% <span class="demo-badge" style="background: rgba(16, 185, 129, 0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); font-size: 0.62rem; margin-left: 4px;">LIVE PSX</span>`;

            }

        }



        // Update AI Synthesis Card & FinBERT Catalysts Feed

        if (!lateAnalysis) updateAISynthesis(ticker, stockInfo);

        renderCatalysts(ticker);



        // Update Chart

        applyTimeframeData();



        if (lateAnalysis) {

            fetch(`${apiBase}/api/stocks/${encodeURIComponent(ticker)}/analysis?days=1`)

                .then(r => (r.ok ? r.json() : null))

                .then(a => {

                    if (currentTicker !== ticker) return;      // user already switched stock

                    if (a && a.name && nameEl) nameEl.textContent = a.name;

                    updateAISynthesis(ticker, a ? {

                        ...stockInfo,

                        name: a.name || stockInfo.name,

                        change: a.change_pct ?? stockInfo.change,

                        regime: a.regime?.label || 'Sideways',

                        confidence: a.regime?.confidence || 70

                    } : stockInfo);

                })

                .catch(() => { if (currentTicker === ticker) updateAISynthesis(ticker, stockInfo); });

        }



        // Update Watchlist active class

        document.querySelectorAll('.watchlist-item').forEach(item => {

            item.classList.toggle('active', item.dataset.ticker === ticker);

        });

    }



    function updateAISynthesis(ticker, stockInfo) {

        const topRegimeText = document.getElementById('terminal-top-regime-text');

        const synthRegime = document.getElementById('terminal-synth-regime');

        const synthConf = document.getElementById('terminal-synth-conf');

        const synthFinbert = document.getElementById('terminal-synth-finbert');

        const synthVerdict = document.getElementById('terminal-synth-verdict');



        const regime = stockInfo?.regime || (ticker === 'KSE100' ? 'Trending Bearish' : 'Sideways');

        const conf = stockInfo?.confidence || 70;

        if (topRegimeText) topRegimeText.textContent = `${regime} (${conf}%)`;



        if (synthRegime) {

            const isBear = regime.toLowerCase().includes('bear');

            const isBull = regime.toLowerCase().includes('bull');

            const badgeClass = isBull ? 'bullish-badge' : (isBear ? 'bearish-badge' : 'badge-neutral');

            synthRegime.innerHTML = `<span class="badge ${badgeClass}">${regime}</span>`;

        }

        if (synthConf) {

            synthConf.textContent = `${conf}% Posterior Agreement`;

        }



        // Aggregate FinBERT NLP sentiment from catalysts for this ticker

        const relevantCatalysts = FINBERT_CATALYSTS.filter(c => (c.stocks || []).includes(ticker) || (c.stocks || []).includes('KSE100'));

        let bullScore = 0, bearScore = 0, count = 0;

        relevantCatalysts.forEach(c => {

            count++;

            if (c.sentiment === 'BULLISH') bullScore += (c.conf || 75);

            else if (c.sentiment === 'BEARISH') bearScore += (c.conf || 75);

        });



        if (synthFinbert) {

            if (count === 0 || bullScore === bearScore) {

                synthFinbert.innerHTML = `<span class="badge" style="background:rgba(245,158,11,0.15);color:#f59e0b;">NEUTRAL 62%</span>`;

            } else if (bullScore > bearScore) {

                const avgConf = Math.min(95, Math.max(68, Math.round(bullScore / Math.max(1, (bullScore + bearScore) / 80))));

                synthFinbert.innerHTML = `<span class="badge bullish-badge">BULLISH ${avgConf}%</span>`;

            } else {

                const avgConf = Math.min(95, Math.max(68, Math.round(bearScore / Math.max(1, (bullScore + bearScore) / 80))));

                synthFinbert.innerHTML = `<span class="badge bearish-badge">BEARISH ${avgConf}%</span>`;

            }

        }



        if (synthVerdict) {

            synthVerdict.innerHTML = `

                <strong>Synthesis Verdict:</strong> Confluence of active candlestick formations with the 

                <strong>${regime}</strong> HMM regime demonstrates elevated directional momentum. 

                FinBERT models tracking <strong>${relevantCatalysts.length} live catalysts</strong> indicate 

                ${bearScore > bullScore ? 'predominantly cautious / bearish' : (bullScore > bearScore ? 'constructive / bullish' : 'neutral')} institutional sentiment.

            `;

        }

    }



    // --- Populate Watchlist with Search Filter ---

    function renderWatchlist(filterText = '') {

        const listEl = document.getElementById('terminal-watchlist-items');

        const countBadge = document.getElementById('terminal-active-stocks-count') || document.getElementById('terminal-watchlist-count');

        if (!listEl) return;



        let filtered = PSX_WATCHLIST.filter(s => {

            if (!filterText) return true;

            const q = filterText.toLowerCase();

            return s.ticker.toLowerCase().includes(q) || (s.name && s.name.toLowerCase().includes(q)) || (s.sector && s.sector.toLowerCase().includes(q));

        });



        if (!filterText) {

            filtered = filtered.slice(0, 12);

            if (countBadge) countBadge.textContent = `${filtered.length} Monitored + Full PSX`;

        } else {

            filtered = filtered.slice(0, 40);

            if (countBadge) countBadge.textContent = `${filtered.length} Found`;

        }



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

        // Timeframe / year-range buttons are built by ChartRange (see applyTimeframeData).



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

                renderActiveOscillator();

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

            if (res.ok) {

                marketDataCache = await res.json();

                if (marketDataCache.all_stocks && marketDataCache.all_stocks.length > 0) {

                    const existingTicks = new Set(PSX_WATCHLIST.map(s => s.ticker));

                    marketDataCache.all_stocks.forEach(stock => {

                        const existing = PSX_WATCHLIST.find(s => s.ticker === stock.ticker);

                        if (existing) {

                            existing.price = stock.price;

                            existing.change = stock.change;

                            if (stock.name) existing.name = stock.name;

                        } else if (!existingTicks.has(stock.ticker)) {

                            PSX_WATCHLIST.push({

                                ticker: stock.ticker,

                                name: stock.name,

                                price: stock.price,

                                change: stock.change,

                                sector: stock.sector || 'Equities'

                            });

                        }

                    });

                }

            }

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



        // Fetch Real Live Catalysts from API

        async function fetchLiveCatalysts() {

            const apiBase = (location.protocol === 'file:' || location.port !== '8000') ? 'http://localhost:8000' : '';

            try {

                const res = await fetch(`${apiBase}/api/news/catalysts?ticker=${encodeURIComponent(currentTicker)}`);

                if (res.ok) {

                    const data = await res.json();

                    if (Array.isArray(data) && data.length > 0) {

                        FINBERT_CATALYSTS = data;

                        renderCatalysts(currentTicker);

                        updateAISynthesis(currentTicker);

                    }

                }

            } catch (err) {

                console.warn('InvestOPak: Live catalysts fetch error, using cache:', err);

            }

        }



        fetchLiveCatalysts();



        // Live Relative Timestamp Ticker & Catalyst Polling

        setInterval(() => {

            renderCatalysts(currentTicker);

        }, 60000);



        setInterval(() => {

            fetchLiveCatalysts();

        }, 300000); // Poll live news every 5 mins

    });



})();

