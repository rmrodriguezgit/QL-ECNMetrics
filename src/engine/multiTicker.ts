import { createRng, randNormal } from './stats';
import { DataRow, Dataset } from './types';

export type AlignMode = 'inner' | 'ffill';

export interface OHLCVBar {
  fecha: string;
  Open: number;
  High: number;
  Low: number;
  Close: number;
  Volume: number;
}

export interface TickerTASummary {
  ticker: string;
  n: number;
  lastClose: number;
  totalReturnPct: number;
  annualizedReturn: number;
  annualizedVol: number;
  rlaTotal: number;
  sharpeSimple: number;
  rsi14: number;
  rsiState: 'overbought' | 'oversold' | 'neutral';
  macdLine: number;
  macdSignal: number;
  macdHist: number;
  macdTrend: 'Alcista' | 'Bajista';
  bbPctB: number;
  bbWidth: number;
  bbPosition: 'Sobre banda sup.' | 'Zona alta' | 'Neutral' | 'Zona baja' | 'Bajo banda inf.';
  emaFast: number;
  smaSlow: number;
  maSignal: number; // 1, -1, 0
  maRegime: 'Alcista' | 'Bajista';
  vwap20: number;
  aboveVwap: boolean;
  volRatio20: number;
  mfi14: number;
  obvLast: number;
  lastPattern: string;
}

export interface TickerIndicatorSeries {
  ticker: string;
  close: number[];
  base100: number[];
  rlaPct: number[];
  simpleRet: number[];
  logRet: number[];
  rsi: (number | null)[];
  macdLine: (number | null)[];
  macdSignal: (number | null)[];
  macdHist: (number | null)[];
  bbMiddle: (number | null)[];
  bbUpper: (number | null)[];
  bbLower: (number | null)[];
  vwap: (number | null)[];
  emaFast: (number | null)[];
  smaSlow: (number | null)[];
}

export interface MultiTickerResult {
  title: string;
  tickers: string[]; // investable assets only (excludes benchmarkTicker)
  benchmarkTicker?: string;
  benchmarkSummary?: TickerTASummary;
  benchmarkSeries?: TickerIndicatorSeries;
  benchmarkReturns?: number[];
  benchmarkLogReturns?: number[];
  benchmarkCorr?: number[]; // correlation of each investable ticker vs benchmark
  align: AlignMode;
  interval: '1d' | '1wk' | '1mo';
  dates: string[];
  sourceNote: string;
  summaries: TickerTASummary[];
  seriesByTicker: Record<string, TickerIndicatorSeries>;
  returnsByTicker: Record<string, number[]>; // simple daily returns aligned (length dates.length - 1)
  logReturnsByTicker: Record<string, number[]>;
  corrMatrix: number[][];
  covMatrix: number[][]; // annualized covariance matrix
  dataset: Dataset; // wide dataset with close + rla columns (includes benchmark column if present)
}

interface SyntheticAssetProfile {
  basePrice: number;
  annualDrift: number;
  annualVol: number;
  marketBeta: number;
  avgVolume: number;
}

const KNOWN_PROFILES: Record<string, SyntheticAssetProfile> = {
  SPY: { basePrice: 440, annualDrift: 0.11, annualVol: 0.16, marketBeta: 1.0, avgVolume: 65000000 },
  '^GSPC': { basePrice: 4400, annualDrift: 0.11, annualVol: 0.16, marketBeta: 1.0, avgVolume: 3500000000 },
  QQQ: { basePrice: 380, annualDrift: 0.15, annualVol: 0.22, marketBeta: 1.25, avgVolume: 48000000 },
  AAPL: { basePrice: 180, annualDrift: 0.16, annualVol: 0.26, marketBeta: 1.18, avgVolume: 58000000 },
  MSFT: { basePrice: 340, annualDrift: 0.17, annualVol: 0.24, marketBeta: 1.1, avgVolume: 26000000 },
  NVDA: { basePrice: 65, annualDrift: 0.34, annualVol: 0.44, marketBeta: 1.65, avgVolume: 46000000 },
  GOOGL: { basePrice: 138, annualDrift: 0.14, annualVol: 0.27, marketBeta: 1.12, avgVolume: 28000000 },
  AMZN: { basePrice: 145, annualDrift: 0.16, annualVol: 0.3, marketBeta: 1.22, avgVolume: 42000000 },
  META: { basePrice: 310, annualDrift: 0.22, annualVol: 0.36, marketBeta: 1.32, avgVolume: 18000000 },
  GLD: { basePrice: 188, annualDrift: 0.08, annualVol: 0.14, marketBeta: 0.08, avgVolume: 8000000 },
  TLT: { basePrice: 98, annualDrift: 0.03, annualVol: 0.15, marketBeta: -0.25, avgVolume: 24000000 },
  'BTC-USD': { basePrice: 36000, annualDrift: 0.32, annualVol: 0.56, marketBeta: 0.85, avgVolume: 28000000000 },
  'NAFTRAC.MX': { basePrice: 54, annualDrift: 0.09, annualVol: 0.18, marketBeta: 0.65, avgVolume: 5000000 },
  '^MXX': { basePrice: 54000, annualDrift: 0.09, annualVol: 0.17, marketBeta: 0.62, avgVolume: 120000000 },
};

function hashSeed(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h >>> 0) % 999999 + 17;
}

export function parseTickerList(raw: unknown, fallback = 'AAPL,MSFT,NVDA,GOOGL,SPY'): string[] {
  const s = typeof raw === 'string' && raw.trim() ? raw.trim() : fallback;
  const parts = s
    .split(/[,;\s]+/)
    .map((t) => t.trim().toUpperCase().replace(/[^A-Z0-9.^=_-]/g, ''))
    .filter(Boolean);
  const uniq = Array.from(new Set(parts));
  return uniq.length > 0 ? uniq.slice(0, 15) : ['SPY'];
}

export function generateSyntheticMultiOHLCV(
  tickers: string[],
  bars = 360,
  interval: '1d' | '1wk' | '1mo' = '1d',
  seedBase = 2026
): Record<string, OHLCVBar[]> {
  const dt = interval === '1mo' ? 1 / 12 : interval === '1wk' ? 1 / 52 : 1 / 252;
  const sqrtDt = Math.sqrt(dt);
  const marketRng = createRng(seedBase + 101);

  // Build business-day dates ending 2026-01-01
  const dates: string[] = [];
  const cursor = new Date('2024-06-01T00:00:00Z');
  if (interval === '1d') {
    cursor.setUTCDate(cursor.getUTCDate() - Math.floor(bars * 1.45));
    while (dates.length < bars) {
      const dow = cursor.getUTCDay();
      if (dow !== 0 && dow !== 6) dates.push(cursor.toISOString().slice(0, 10));
      cursor.setUTCDate(cursor.getUTCDate() + 1);
    }
  } else if (interval === '1wk') {
    cursor.setUTCDate(cursor.getUTCDate() - bars * 7);
    while (dates.length < bars) {
      dates.push(cursor.toISOString().slice(0, 10));
      cursor.setUTCDate(cursor.getUTCDate() + 7);
    }
  } else {
    cursor.setUTCMonth(cursor.getUTCMonth() - bars);
    while (dates.length < bars) {
      dates.push(cursor.toISOString().slice(0, 10));
      cursor.setUTCMonth(cursor.getUTCMonth() + 1);
    }
  }

  // Generate shared market factor with stochastic volatility clustering (mild GARCH dynamics)
  const marketZ: number[] = [];
  let mVar = 1.0;
  for (let i = 0; i < bars; i++) {
    const eps = randNormal(marketRng);
    mVar = 0.08 + 0.14 * eps * eps + 0.78 * mVar;
    const z = eps * Math.sqrt(Math.min(4.0, Math.max(0.4, mVar)));
    marketZ.push(z);
  }

  const out: Record<string, OHLCVBar[]> = {};
  for (const ticker of tickers) {
    const prof = KNOWN_PROFILES[ticker] ?? {
      basePrice: 80 + (hashSeed(ticker) % 180),
      annualDrift: 0.08 + ((hashSeed(ticker + 'd') % 14) / 100),
      annualVol: 0.18 + ((hashSeed(ticker + 'v') % 20) / 100),
      marketBeta: 0.6 + ((hashSeed(ticker + 'b') % 90) / 100),
      avgVolume: 12000000,
    };
    const rng = createRng(seedBase + hashSeed(ticker));
    const barsOut: OHLCVBar[] = [];
    let price = prof.basePrice;
    const idioWeight = Math.sqrt(Math.max(0.15, 1 - Math.min(0.85, prof.marketBeta * prof.marketBeta * 0.45)));
    const mktWeight = Math.sign(prof.marketBeta) * Math.sqrt(Math.min(0.85, Math.abs(prof.marketBeta) * 0.42));

    for (let i = 0; i < bars; i++) {
      const idio = randNormal(rng);
      const shock = mktWeight * marketZ[i] + idioWeight * idio;
      const ret = (prof.annualDrift - 0.5 * prof.annualVol * prof.annualVol) * dt + prof.annualVol * sqrtDt * shock;
      const open = price;
      const close = Math.max(0.5, open * Math.exp(Math.max(-0.22, Math.min(0.22, ret))));
      const range = Math.max(open, close) * (0.005 + Math.abs(randNormal(rng)) * prof.annualVol * sqrtDt * 0.6);
      const high = Math.max(open, close) + range * (0.35 + rng() * 0.45);
      const low = Math.max(0.2, Math.min(open, close) - range * (0.35 + rng() * 0.45));
      const vol = Math.round(prof.avgVolume * (0.65 + Math.abs(shock) * 0.45 + rng() * 0.55));
      barsOut.push({
        fecha: dates[i],
        Open: Number(open.toFixed(2)),
        High: Number(high.toFixed(2)),
        Low: Number(low.toFixed(2)),
        Close: Number(close.toFixed(2)),
        Volume: vol,
      });
      price = close;
    }
    out[ticker] = barsOut;
  }
  return out;
}

export function alignMultiTickerBars(
  raw: Record<string, OHLCVBar[]>,
  tickers: string[],
  align: AlignMode
): { dates: string[]; aligned: Record<string, OHLCVBar[]> } {
  const activeTickers = tickers.filter((t) => Array.isArray(raw[t]) && raw[t].length > 0);
  if (activeTickers.length === 0) return { dates: [], aligned: {} };

  const maps = new Map<string, Map<string, OHLCVBar>>();
  const allDatesSet = new Set<string>();
  for (const t of activeTickers) {
    const m = new Map<string, OHLCVBar>();
    for (const b of raw[t]) {
      m.set(b.fecha, b);
      allDatesSet.add(b.fecha);
    }
    maps.set(t, m);
  }
  const sortedDates = Array.from(allDatesSet).sort();

  let dates: string[];
  if (align === 'inner') {
    dates = sortedDates.filter((d) => activeTickers.every((t) => maps.get(t)!.has(d)));
    // Safety fallback to ffill if intersection is too small
    if (dates.length < 15) {
      dates = sortedDates;
    }
  } else {
    dates = sortedDates;
  }

  const aligned: Record<string, OHLCVBar[]> = {};
  for (const t of activeTickers) {
    const m = maps.get(t)!;
    const out: OHLCVBar[] = [];
    let last: OHLCVBar | null = null;
    for (const d of dates) {
      const found = m.get(d);
      if (found) {
        last = found;
        out.push(found);
      } else if (last) {
        out.push({ ...last, fecha: d, Volume: 0 });
      }
    }
    aligned[t] = out;
  }

  // Ensure exact equal lengths starting from first common valid date under ffill
  const minLen = Math.min(...activeTickers.map((t) => aligned[t].length));
  if (minLen < dates.length) {
    const trimDates = dates.slice(dates.length - minLen);
    for (const t of activeTickers) {
      aligned[t] = aligned[t].slice(aligned[t].length - minLen);
    }
    return { dates: trimDates, aligned };
  }
  return { dates, aligned };
}

function calcSMA(vals: number[], window: number): (number | null)[] {
  const out: (number | null)[] = new Array(vals.length).fill(null);
  let sum = 0;
  for (let i = 0; i < vals.length; i++) {
    sum += vals[i];
    if (i >= window) sum -= vals[i - window];
    if (i >= window - 1) out[i] = sum / window;
  }
  return out;
}

function calcEMA(vals: number[], span: number): (number | null)[] {
  const out: (number | null)[] = new Array(vals.length).fill(null);
  if (vals.length === 0) return out;
  const alpha = 2 / (span + 1);
  let prev = vals[0];
  out[0] = prev;
  for (let i = 1; i < vals.length; i++) {
    prev = alpha * vals[i] + (1 - alpha) * prev;
    out[i] = prev;
  }
  return out;
}

function calcRSIWilder(close: number[], window = 14): (number | null)[] {
  const out: (number | null)[] = new Array(close.length).fill(null);
  if (close.length <= window) return out;
  let gainSum = 0;
  let lossSum = 0;
  for (let i = 1; i <= window; i++) {
    const d = close[i] - close[i - 1];
    if (d > 0) gainSum += d;
    else lossSum -= d;
  }
  let avgGain = gainSum / window;
  let avgLoss = lossSum / window;
  out[window] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
  for (let i = window + 1; i < close.length; i++) {
    const d = close[i] - close[i - 1];
    avgGain = ((avgGain * (window - 1)) + (d > 0 ? d : 0)) / window;
    avgLoss = ((avgLoss * (window - 1)) + (d < 0 ? -d : 0)) / window;
    out[i] = avgLoss === 0 ? 100 : 100 - 100 / (1 + avgGain / avgLoss);
  }
  return out;
}

function calcMACD(close: number[], fast = 12, slow = 26, signal = 9) {
  const ef = calcEMA(close, fast);
  const es = calcEMA(close, slow);
  const line = close.map((_, i) => (ef[i] !== null && es[i] !== null ? ef[i]! - es[i]! : null));
  const validLine = line.map((v) => v ?? 0);
  const sig = calcEMA(validLine, signal);
  const hist = line.map((v, i) => (v !== null && sig[i] !== null ? v - sig[i]! : null));
  return { line, sig, hist };
}

function calcBB(close: number[], window = 20, k = 2) {
  const mid = calcSMA(close, window);
  const upper: (number | null)[] = new Array(close.length).fill(null);
  const lower: (number | null)[] = new Array(close.length).fill(null);
  for (let i = window - 1; i < close.length; i++) {
    const m = mid[i]!;
    let s2 = 0;
    for (let j = i - window + 1; j <= i; j++) s2 += (close[j] - m) ** 2;
    const sd = Math.sqrt(s2 / window);
    upper[i] = m + k * sd;
    lower[i] = m - k * sd;
  }
  return { mid, upper, lower };
}

function calcVWAP(bars: OHLCVBar[], window = 20): (number | null)[] {
  const out: (number | null)[] = new Array(bars.length).fill(null);
  for (let i = 0; i < bars.length; i++) {
    const start = Math.max(0, i - window + 1);
    let pv = 0;
    let vSum = 0;
    for (let j = start; j <= i; j++) {
      const tp = (bars[j].High + bars[j].Low + bars[j].Close) / 3;
      pv += tp * bars[j].Volume;
      vSum += bars[j].Volume;
    }
    out[i] = vSum > 0 ? pv / vSum : bars[i].Close;
  }
  return out;
}

function detectLastCandlePattern(bars: OHLCVBar[]): string {
  if (bars.length < 3) return 'Neutral';
  const cur = bars[bars.length - 1];
  const prev = bars[bars.length - 2];
  const body = Math.abs(cur.Close - cur.Open);
  const range = Math.max(1e-6, cur.High - cur.Low);
  const upper = cur.High - Math.max(cur.Open, cur.Close);
  const lower = Math.min(cur.Open, cur.Close) - cur.Low;
  if (body / range <= 0.1) return 'Doji';
  if (lower >= 2 * body && upper <= body * 0.6) return 'Hammer (+)';
  if (upper >= 2 * body && lower <= body * 0.6) return 'Shooting Star (-)';
  if (prev.Close < prev.Open && cur.Close > cur.Open && cur.Open <= prev.Close && cur.Close >= prev.Open) {
    return 'Engulfing (+)';
  }
  if (prev.Close > prev.Open && cur.Close < cur.Open && cur.Open >= prev.Close && cur.Close <= prev.Open) {
    return 'Engulfing (-)';
  }
  return cur.Close >= cur.Open ? 'Vela Alcista' : 'Vela Bajista';
}

export function annualizationFactor(interval: '1d' | '1wk' | '1mo'): number {
  return interval === '1mo' ? 12 : interval === '1wk' ? 52 : 252;
}

export function computeCorrelationAndCov(
  tickers: string[],
  returnsByTicker: Record<string, number[]>,
  annFactor = 252
): { corrMatrix: number[][]; covMatrix: number[][] } {
  const k = tickers.length;
  const n = Math.min(...tickers.map((t) => returnsByTicker[t]?.length ?? 0));
  const means = tickers.map((t) => {
    const r = returnsByTicker[t] ?? [];
    if (n === 0) return 0;
    let s = 0;
    for (let i = 0; i < n; i++) s += r[i];
    return s / n;
  });

  const covMatrix: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  const corrMatrix: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  const stds: number[] = new Array(k).fill(0);

  for (let i = 0; i < k; i++) {
    for (let j = i; j < k; j++) {
      let s = 0;
      const ri = returnsByTicker[tickers[i]] ?? [];
      const rj = returnsByTicker[tickers[j]] ?? [];
      for (let t = 0; t < n; t++) {
        s += (ri[t] - means[i]) * (rj[t] - means[j]);
      }
      const c = n > 1 ? s / (n - 1) : 0;
      covMatrix[i][j] = c * annFactor;
      covMatrix[j][i] = c * annFactor;
    }
    stds[i] = Math.sqrt(Math.max(1e-12, covMatrix[i][i]));
  }

  for (let i = 0; i < k; i++) {
    for (let j = 0; j < k; j++) {
      corrMatrix[i][j] = i === j ? 1 : Math.max(-1, Math.min(1, covMatrix[i][j] / (stds[i] * stds[j])));
    }
  }
  return { corrMatrix, covMatrix };
}

export function buildMultiTickerResult(
  rawBars: Record<string, OHLCVBar[]>,
  requestedTickers: string[],
  interval: '1d' | '1wk' | '1mo',
  align: AlignMode,
  sourceNote: string,
  fastWindow = 9,
  slowWindow = 21,
  rfAnnual = 0.04,
  benchmarkTickerInput?: string
): MultiTickerResult {
  const cleanBench = (benchmarkTickerInput ?? '').trim().toUpperCase();
  const useBench = cleanBench.length > 0 && cleanBench !== 'NONE';
  const fetchList = useBench
    ? Array.from(new Set([...requestedTickers, cleanBench]))
    : Array.from(new Set(requestedTickers));
  const { dates, aligned } = alignMultiTickerBars(rawBars, fetchList, align);
  const allAlignedTickers = Object.keys(aligned);

  const hasSeparateBench = useBench && allAlignedTickers.includes(cleanBench);
  const investableCandidates = hasSeparateBench
    ? allAlignedTickers.filter((t) => t !== cleanBench)
    : allAlignedTickers;
  // Fallback if user only passed the benchmark itself
  const tickers = investableCandidates.length > 0 ? investableCandidates : allAlignedTickers;
  const effectiveBench = hasSeparateBench && investableCandidates.length > 0 ? cleanBench : undefined;
  const annFactor = annualizationFactor(interval);

  const allSummariesByTk: Record<string, TickerTASummary> = {};
  const allSeriesByTk: Record<string, TickerIndicatorSeries> = {};
  const allReturnsByTk: Record<string, number[]> = {};
  const allLogReturnsByTk: Record<string, number[]> = {};

  for (const ticker of allAlignedTickers) {
    const bars = aligned[ticker];
    const close = bars.map((b) => b.Close);
    const n = close.length;
    const p0 = close[0] || 1;
    const base100 = close.map((c) => (c / p0) * 100);
    const simpleRet: number[] = [];
    const logRet: number[] = [];
    const rlaPct: number[] = [0];
    let rlaCum = 0;
    for (let i = 1; i < n; i++) {
      const r = close[i - 1] > 0 ? (close[i] - close[i - 1]) / close[i - 1] : 0;
      const lr = close[i - 1] > 0 && close[i] > 0 ? Math.log(close[i] / close[i - 1]) : 0;
      simpleRet.push(r);
      logRet.push(lr);
      rlaCum += lr;
      rlaPct.push((Math.exp(rlaCum) - 1) * 100);
    }

    const rsi = calcRSIWilder(close, 14);
    const macd = calcMACD(close, 12, 26, 9);
    const bb = calcBB(close, 20, 2);
    const vwap = calcVWAP(bars, 20);
    const emaFast = calcEMA(close, fastWindow);
    const smaSlow = calcSMA(close, slowWindow);

    // Volume stats
    const vols = bars.map((b) => b.Volume);
    const volSma = calcSMA(vols, 20);
    const lastVol = vols[n - 1] ?? 0;
    const lastVolSma = volSma[n - 1] ?? (lastVol || 1);
    const volRatio20 = lastVolSma > 0 ? lastVol / lastVolSma : 1;

    // OBV
    let obv = 0;
    for (let i = 1; i < n; i++) {
      if (close[i] > close[i - 1]) obv += vols[i];
      else if (close[i] < close[i - 1]) obv -= vols[i];
    }

    // MFI 14
    let posFlow = 0;
    let negFlow = 0;
    const mfiStart = Math.max(1, n - 14);
    for (let i = mfiStart; i < n; i++) {
      const tpCur = (bars[i].High + bars[i].Low + bars[i].Close) / 3;
      const tpPrev = (bars[i - 1].High + bars[i - 1].Low + bars[i - 1].Close) / 3;
      const mf = tpCur * bars[i].Volume;
      if (tpCur >= tpPrev) posFlow += mf;
      else negFlow += mf;
    }
    const mfi14 = negFlow === 0 ? 100 : 100 - 100 / (1 + posFlow / negFlow);

    // Annualized metrics
    const meanRet = simpleRet.length > 0 ? simpleRet.reduce((a, b) => a + b, 0) / simpleRet.length : 0;
    const varRet =
      simpleRet.length > 1
        ? simpleRet.reduce((a, b) => a + (b - meanRet) ** 2, 0) / (simpleRet.length - 1)
        : 0;
    const annualizedReturn = meanRet * annFactor;
    const annualizedVol = Math.sqrt(varRet * annFactor);
    const sharpeSimple = annualizedVol > 1e-8 ? (annualizedReturn - rfAnnual) / annualizedVol : 0;

    const lastClose = close[n - 1] ?? 0;
    const lastRsi = rsi[n - 1] ?? 50;
    const rsiState = lastRsi >= 70 ? 'overbought' : lastRsi <= 30 ? 'oversold' : 'neutral';
    const lastMacdL = macd.line[n - 1] ?? 0;
    const lastMacdS = macd.sig[n - 1] ?? 0;
    const lastMacdH = macd.hist[n - 1] ?? 0;
    const lastBbMid = bb.mid[n - 1] ?? lastClose;
    const lastBbUp = bb.upper[n - 1] ?? lastClose;
    const lastBbLow = bb.lower[n - 1] ?? lastClose;
    const bbSpan = Math.max(1e-8, lastBbUp - lastBbLow);
    const bbPctB = (lastClose - lastBbLow) / bbSpan;
    const bbWidth = lastBbMid > 0 ? bbSpan / lastBbMid : 0;
    const bbPosition =
      bbPctB > 1
        ? 'Sobre banda sup.'
        : bbPctB >= 0.75
          ? 'Zona alta'
          : bbPctB <= 0
            ? 'Bajo banda inf.'
            : bbPctB <= 0.25
              ? 'Zona baja'
              : 'Neutral';

    const lastEf = emaFast[n - 1] ?? lastClose;
    const lastSs = smaSlow[n - 1] ?? lastClose;
    const prevEf = emaFast[Math.max(0, n - 2)] ?? lastEf;
    const prevSs = smaSlow[Math.max(0, n - 2)] ?? lastSs;
    const maSignal = prevEf <= prevSs && lastEf > lastSs ? 1 : prevEf >= prevSs && lastEf < lastSs ? -1 : 0;
    const lastVwap = vwap[n - 1] ?? lastClose;

    allSummariesByTk[ticker] = {
      ticker,
      n,
      lastClose,
      totalReturnPct: ((lastClose / p0) - 1) * 100,
      annualizedReturn,
      annualizedVol,
      rlaTotal: rlaCum,
      sharpeSimple,
      rsi14: lastRsi,
      rsiState,
      macdLine: lastMacdL,
      macdSignal: lastMacdS,
      macdHist: lastMacdH,
      macdTrend: lastMacdL >= lastMacdS ? 'Alcista' : 'Bajista',
      bbPctB,
      bbWidth,
      bbPosition,
      emaFast: lastEf,
      smaSlow: lastSs,
      maSignal,
      maRegime: lastEf >= lastSs ? 'Alcista' : 'Bajista',
      vwap20: lastVwap,
      aboveVwap: lastClose >= lastVwap,
      volRatio20,
      mfi14,
      obvLast: obv,
      lastPattern: detectLastCandlePattern(bars),
    };

    allSeriesByTk[ticker] = {
      ticker,
      close,
      base100,
      rlaPct,
      simpleRet,
      logRet,
      rsi,
      macdLine: macd.line,
      macdSignal: macd.sig,
      macdHist: macd.hist,
      bbMiddle: bb.mid,
      bbUpper: bb.upper,
      bbLower: bb.lower,
      vwap,
      emaFast,
      smaSlow,
    };
    allReturnsByTk[ticker] = simpleRet;
    allLogReturnsByTk[ticker] = logRet;
  }

  const summaries: TickerTASummary[] = tickers.map((t) => allSummariesByTk[t]);
  const seriesByTicker: Record<string, TickerIndicatorSeries> = {};
  const returnsByTicker: Record<string, number[]> = {};
  const logReturnsByTicker: Record<string, number[]> = {};
  for (const t of tickers) {
    seriesByTicker[t] = allSeriesByTk[t];
    returnsByTicker[t] = allReturnsByTk[t];
    logReturnsByTicker[t] = allLogReturnsByTk[t];
  }

  const { corrMatrix, covMatrix } = computeCorrelationAndCov(tickers, returnsByTicker, annFactor);

  // Separate correlation vector of each investable asset vs benchmark
  let benchmarkCorr: number[] | undefined;
  if (effectiveBench && allReturnsByTk[effectiveBench]) {
    const bR = allReturnsByTk[effectiveBench];
    const bMean = bR.reduce((a, b) => a + b, 0) / Math.max(1, bR.length);
    const bVar = bR.reduce((a, b) => a + (b - bMean) ** 2, 0);
    benchmarkCorr = tickers.map((t) => {
      const aR = returnsByTicker[t];
      const len = Math.min(aR.length, bR.length);
      const aMean = aR.slice(0, len).reduce((a, b) => a + b, 0) / Math.max(1, len);
      let num = 0;
      let aVar = 0;
      for (let i = 0; i < len; i++) {
        num += (aR[i] - aMean) * (bR[i] - bMean);
        aVar += (aR[i] - aMean) ** 2;
      }
      const den = Math.sqrt(aVar * bVar);
      return den > 1e-12 ? num / den : 0;
    });
  }

  // Build standardized wide Dataset (investable assets + benchmark column if separated)
  const dsTickers = effectiveBench ? [...tickers, effectiveBench] : tickers;
  const safeCol = (t: string) => t.replace(/[^A-Za-z0-9_]/g, '_');
  const columns = ['periodo'];
  for (const t of dsTickers) {
    const s = safeCol(t);
    columns.push(s);
    columns.push(`${s}_rla`);
  }
  const rows: DataRow[] = dates.map((fecha, i) => {
    const row: DataRow = { periodo: fecha };
    for (const t of dsTickers) {
      const s = safeCol(t);
      row[s] = Number((allSeriesByTk[t].close[i] ?? 0).toFixed(4));
      row[`${s}_rla`] = Number(((allSeriesByTk[t].rlaPct[i] ?? 0) / 100).toFixed(6));
    }
    return row;
  });

  const dataset: Dataset = {
    name: `Multi-Ticker (${tickers.join(', ')}${effectiveBench ? ` | Ref: ${effectiveBench}` : ''})`,
    source: sourceNote,
    columns,
    numericColumns: columns.filter((c) => c !== 'periodo'),
    rows,
  };

  return {
    title: `Comparativa Multi-Ticker (${tickers.length} activos${effectiveBench ? ` · Ref: ${effectiveBench}` : ''})`,
    tickers,
    benchmarkTicker: effectiveBench,
    benchmarkSummary: effectiveBench ? allSummariesByTk[effectiveBench] : undefined,
    benchmarkSeries: effectiveBench ? allSeriesByTk[effectiveBench] : undefined,
    benchmarkReturns: effectiveBench ? allReturnsByTk[effectiveBench] : undefined,
    benchmarkLogReturns: effectiveBench ? allLogReturnsByTk[effectiveBench] : undefined,
    benchmarkCorr,
    align,
    interval,
    dates,
    sourceNote,
    summaries,
    seriesByTicker,
    returnsByTicker,
    logReturnsByTicker,
    corrMatrix,
    covMatrix,
    dataset,
  };
}
