import { createRng, randNormal } from './stats';
import { DataRow, Dataset, NodeParams } from './types';

export type NANPolicy = 'keep' | 'drop' | 'bfill_warmup';
export type MAType = 'SMA' | 'EMA';
export type AntiLeakageMode = 'off' | 'shift1';

export type TANodeKind =
  | 'simple_return'
  | 'log_return'
  | 'cumulative_return'
  | 'cumulative_log_return'
  | 'sma'
  | 'ema'
  | 'ma_crossover'
  | 'rsi'
  | 'macd'
  | 'bollinger_bands'
  | 'vwap'
  | 'volume_indicators'
  | 'candlestick_patterns';

export interface TAToolContract {
  id: TANodeKind;
  name: string;
  category: 'Rendimientos' | 'Tendencia' | 'Momentum y Volatilidad' | 'Volumen y Velas';
  requiredColumns: string[];
  generatedColumns: string[];
  warmupFormula: string;
  parameters: { key: string; type: string; defaultValue: string | number; min?: number; max?: number }[];
}

export interface TASummaryMetric {
  label: string;
  value: string;
  tone?: 'neutral' | 'positive' | 'negative' | 'accent';
}

export interface TechnicalAnalysisResult {
  kind: TANodeKind;
  title: string;
  subtitle: string;
  dataset: Dataset;
  warmupPeriod: number;
  droppedWarmupRows: number;
  nanPolicy: NANPolicy;
  antiLeakageApplied: boolean;
  generatedColumns: string[];
  priceCol: string;
  summaryMetrics: TASummaryMetric[];
  formulas: string[];
  notes: string[];
  overlayConfig: {
    showCandles: boolean;
    smaCols: string[];
    emaCols: string[];
    bbCols?: { upper: string; middle: string; lower: string; width: string; pctB: string };
    vwapCol?: string;
    signalCol?: string;
    rsiCols?: { value: string; overbought: number; oversold: number; state: string };
    macdCols?: { line: string; signal: string; hist: string; cross: string };
    volumeCols?: { volume: string; sma: string; ratio: string; obv: string; mfi: string; cmf: string };
    returnCols?: string[];
    patternCols?: string[];
  };
}

export const TA_TOOL_CONTRACTS: Record<TANodeKind, TAToolContract> = {
  simple_return: {
    id: 'simple_return',
    name: 'Rendimiento Simple',
    category: 'Rendimientos',
    requiredColumns: ['Close'],
    generatedColumns: ['simple_return'],
    warmupFormula: 'periods',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'periods', type: 'number', defaultValue: 1, min: 1, max: 252 },
    ],
  },
  log_return: {
    id: 'log_return',
    name: 'Rendimiento Logarítmico',
    category: 'Rendimientos',
    requiredColumns: ['Close'],
    generatedColumns: ['log_return'],
    warmupFormula: 'periods',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'periods', type: 'number', defaultValue: 1, min: 1, max: 252 },
    ],
  },
  cumulative_return: {
    id: 'cumulative_return',
    name: 'Rendimiento Acumulado',
    category: 'Rendimientos',
    requiredColumns: ['simple_return'],
    generatedColumns: ['cumulative_return', 'cumulative_equity'],
    warmupFormula: '0 (sobre rendimientos válidos)',
    parameters: [
      { key: 'return_col', type: 'column', defaultValue: 'simple_return' },
      { key: 'base_value', type: 'number', defaultValue: 1.0, min: 0.01, max: 1000000 },
    ],
  },
  cumulative_log_return: {
    id: 'cumulative_log_return',
    name: 'RLA — Rendimiento Logarítmico Acumulado',
    category: 'Rendimientos',
    requiredColumns: ['log_return'],
    generatedColumns: ['rla', 'rla_simple_equiv'],
    warmupFormula: 'window (o 1 si es acumulado total)',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'log_return' },
      { key: 'input_mode', type: 'select', defaultValue: 'log_return' },
      { key: 'window', type: 'number', defaultValue: 0, min: 0, max: 1000 },
    ],
  },
  sma: {
    id: 'sma',
    name: 'SMA — Media Móvil Simple',
    category: 'Tendencia',
    requiredColumns: ['Close'],
    generatedColumns: ['sma_20'],
    warmupFormula: 'window - 1',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'window', type: 'number', defaultValue: 20, min: 2, max: 300 },
    ],
  },
  ema: {
    id: 'ema',
    name: 'EMA — Media Móvil Exponencial',
    category: 'Tendencia',
    requiredColumns: ['Close'],
    generatedColumns: ['ema_12'],
    warmupFormula: 'span - 1',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'span', type: 'number', defaultValue: 12, min: 2, max: 300 },
      { key: 'adjust', type: 'select', defaultValue: 'false' },
    ],
  },
  ma_crossover: {
    id: 'ma_crossover',
    name: 'Cruce de Medias Móviles',
    category: 'Tendencia',
    requiredColumns: ['Close'],
    generatedColumns: ['ma_fast', 'ma_slow', 'ma_spread', 'ma_signal', 'ma_regime'],
    warmupFormula: 'max(fast_window, slow_window)',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'fast_type', type: 'select', defaultValue: 'EMA' },
      { key: 'fast_window', type: 'number', defaultValue: 9, min: 2, max: 200 },
      { key: 'slow_type', type: 'select', defaultValue: 'SMA' },
      { key: 'slow_window', type: 'number', defaultValue: 21, min: 3, max: 300 },
    ],
  },
  rsi: {
    id: 'rsi',
    name: 'RSI — Índice de Fuerza Relativa',
    category: 'Momentum y Volatilidad',
    requiredColumns: ['Close'],
    generatedColumns: ['rsi_value', 'rsi_state', 'rsi_filter_signal'],
    warmupFormula: 'window (suavizado Wilder)',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'window', type: 'number', defaultValue: 14, min: 2, max: 100 },
      { key: 'overbought', type: 'number', defaultValue: 70, min: 50, max: 95 },
      { key: 'oversold', type: 'number', defaultValue: 30, min: 5, max: 50 },
    ],
  },
  macd: {
    id: 'macd',
    name: 'MACD',
    category: 'Momentum y Volatilidad',
    requiredColumns: ['Close'],
    generatedColumns: ['macd_line', 'macd_signal', 'macd_hist', 'macd_cross'],
    warmupFormula: 'slow_period + signal_period - 2',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'fast_period', type: 'number', defaultValue: 12, min: 2, max: 100 },
      { key: 'slow_period', type: 'number', defaultValue: 26, min: 5, max: 200 },
      { key: 'signal_period', type: 'number', defaultValue: 9, min: 2, max: 100 },
    ],
  },
  bollinger_bands: {
    id: 'bollinger_bands',
    name: 'Bandas de Bollinger',
    category: 'Momentum y Volatilidad',
    requiredColumns: ['Close'],
    generatedColumns: ['bb_middle', 'bb_upper', 'bb_lower', 'bb_width', 'bb_pct_b'],
    warmupFormula: 'window - 1',
    parameters: [
      { key: 'column', type: 'column', defaultValue: 'Close' },
      { key: 'window', type: 'number', defaultValue: 20, min: 2, max: 200 },
      { key: 'num_std', type: 'number', defaultValue: 2.0, min: 0.5, max: 5.0 },
    ],
  },
  vwap: {
    id: 'vwap',
    name: 'VWAP — Precio Ponderado por Volumen',
    category: 'Volumen y Velas',
    requiredColumns: ['High', 'Low', 'Close', 'Volume'],
    generatedColumns: ['typical_price', 'vwap', 'vwap_dist_pct'],
    warmupFormula: 'window - 1 (o 0 si es acumulado)',
    parameters: [
      { key: 'window', type: 'number', defaultValue: 20, min: 0, max: 252 },
    ],
  },
  volume_indicators: {
    id: 'volume_indicators',
    name: 'Indicadores de Volumen (OBV, Ratio, MFI, CMF)',
    category: 'Volumen y Velas',
    requiredColumns: ['High', 'Low', 'Close', 'Volume'],
    generatedColumns: ['obv', 'vol_sma', 'vol_ratio', 'mfi', 'cmf', 'vol_spike'],
    warmupFormula: 'max(mfi_window, vol_window)',
    parameters: [
      { key: 'vol_window', type: 'number', defaultValue: 20, min: 2, max: 200 },
      { key: 'mfi_window', type: 'number', defaultValue: 14, min: 2, max: 100 },
      { key: 'spike_threshold', type: 'number', defaultValue: 1.5, min: 1.0, max: 5.0 },
    ],
  },
  candlestick_patterns: {
    id: 'candlestick_patterns',
    name: 'Patrones de Velas Japonesas',
    category: 'Volumen y Velas',
    requiredColumns: ['Open', 'High', 'Low', 'Close'],
    generatedColumns: [
      'candle_body',
      'upper_shadow',
      'lower_shadow',
      'body_to_range_ratio',
      'pat_doji',
      'pat_hammer',
      'pat_inverted_hammer',
      'pat_shooting_star',
      'pat_engulfing',
      'pat_morning_star',
      'pat_evening_star',
      'candle_signal',
    ],
    warmupFormula: '2 (para estrellas de 3 velas)',
    parameters: [
      { key: 'doji_threshold', type: 'number', defaultValue: 0.1, min: 0.01, max: 0.35 },
    ],
  },
};

function roundNum(v: number | null, digits = 6): number | null {
  if (v === null || !Number.isFinite(v)) return null;
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

function getNumArray(rows: DataRow[], col: string): (number | null)[] {
  return rows.map((r) => {
    const v = r[col];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim() !== '') {
      const n = Number(v);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  });
}

function findColumnCaseInsensitive(ds: Dataset, preferred: string, fallbacks: string[] = []): string {
  const exact = ds.columns.find((c) => c === preferred);
  if (exact) return exact;
  const lower = preferred.toLowerCase();
  const ci = ds.columns.find((c) => c.toLowerCase() === lower);
  if (ci) return ci;
  for (const fb of fallbacks) {
    const found = ds.columns.find((c) => c.toLowerCase() === fb.toLowerCase());
    if (found) return found;
  }
  return ds.numericColumns.find((c) => !['periodo', 'obs', 'index', 'year', 'anio'].includes(c.toLowerCase())) ?? ds.numericColumns[0] ?? ds.columns[0];
}

function findOHLCVCols(ds: Dataset) {
  const close = findColumnCaseInsensitive(ds, 'Close', ['adjclose', 'precio', 'price', 'valor']);
  const open = findColumnCaseInsensitive(ds, 'Open', [close]);
  const high = findColumnCaseInsensitive(ds, 'High', [close]);
  const low = findColumnCaseInsensitive(ds, 'Low', [close]);
  const volume = ds.columns.find((c) => c.toLowerCase() === 'volume') ?? ds.columns.find((c) => c.toLowerCase().includes('vol')) ?? '';
  return { open, high, low, close, volume };
}

export function hasOHLCVColumns(ds: Dataset): boolean {
  const lower = new Set(ds.columns.map((c) => c.toLowerCase()));
  return lower.has('open') && lower.has('high') && lower.has('low') && lower.has('close');
}

export function generateSyntheticOHLCV(params: {
  ticker?: string;
  n?: number;
  seed?: number;
  startDate?: string;
}): Dataset {
  const ticker = String(params.ticker || 'SPY').trim().toUpperCase();
  const n = Math.max(60, Math.min(2500, Math.round(Number(params.n ?? 520))));
  const presetSeedMap: Record<string, { start: number; drift: number; vol: number; volBase: number; seed: number; name: string }> = {
    SPY: { start: 385, drift: 0.00045, vol: 0.011, volBase: 72_000_000, seed: 101, name: 'SPDR S&P 500 ETF Trust (SPY)' },
    'BTC-USD': { start: 29500, drift: 0.0009, vol: 0.031, volBase: 26_000_000_000, seed: 202, name: 'Bitcoin USD (BTC-USD)' },
    AAPL: { start: 148, drift: 0.0006, vol: 0.016, volBase: 58_000_000, seed: 303, name: 'Apple Inc. (AAPL)' },
    'NAFTRAC.MX': { start: 51, drift: 0.00032, vol: 0.013, volBase: 14_000_000, seed: 404, name: 'iShares NAFTRAC IPC México (NAFTRAC.MX)' },
  };
  const cfg = presetSeedMap[ticker] ?? {
    start: 100,
    drift: 0.0004,
    vol: 0.015,
    volBase: 10_000_000,
    seed: Math.abs(ticker.split('').reduce((a, ch) => a * 31 + ch.charCodeAt(0), 17)) % 99999,
    name: `${ticker} (OHLCV sintético)`,
  };
  const rng = createRng(Number(params.seed ?? cfg.seed));
  const startMs = Date.parse(`${params.startDate || '2023-01-02'}T00:00:00Z`);
  let dateMs = Number.isFinite(startMs) ? startMs : Date.parse('2023-01-02T00:00:00Z');

  const rows: DataRow[] = [];
  let prevClose = cfg.start;
  for (let i = 0; i < n; i++) {
    // Advance weekday for equities
    if (ticker !== 'BTC-USD') {
      const dow = new Date(dateMs).getUTCDay();
      if (dow === 6) dateMs += 2 * 86400 * 1000;
      if (dow === 0) dateMs += 86400 * 1000;
    }
    const regimeWave = Math.sin(i / 38) * 0.0014 + Math.cos(i / 17) * 0.0007;
    const shock = randNormal(rng) * cfg.vol;
    const open = prevClose * (1 + randNormal(rng) * cfg.vol * 0.25);
    const close = Math.max(0.5, open * Math.exp(cfg.drift + regimeWave + shock));
    const bodyHigh = Math.max(open, close);
    const bodyLow = Math.min(open, close);
    const wickUp = Math.abs(randNormal(rng)) * cfg.vol * 0.65 * bodyHigh;
    const wickDown = Math.abs(randNormal(rng)) * cfg.vol * 0.65 * bodyLow;
    // Inject occasional recognizable candlestick motifs every ~32 bars for didactic presets
    let adjOpen = open;
    let adjClose = close;
    let high = bodyHigh + wickUp;
    let low = Math.max(0.1, bodyLow - wickDown);
    if (i > 5 && i % 41 === 0) {
      // Doji
      adjClose = adjOpen * (1 + (rng() - 0.5) * 0.0008);
      high = Math.max(adjOpen, adjClose) * (1 + cfg.vol * 1.1);
      low = Math.min(adjOpen, adjClose) * (1 - cfg.vol * 1.1);
    } else if (i > 5 && i % 53 === 0) {
      // Hammer
      adjClose = adjOpen * (1 + cfg.vol * 0.45);
      high = adjClose * (1 + cfg.vol * 0.12);
      low = adjOpen * (1 - cfg.vol * 2.2);
    }
    const moveFactor = 1 + Math.min(2.6, Math.abs(shock) / cfg.vol * 0.65);
    const volume = Math.round(cfg.volBase * (0.65 + rng() * 0.7) * moveFactor);
    const digits = cfg.start < 500 ? 2 : 2;
    rows.push({
      periodo: i + 1,
      fecha: new Date(dateMs).toISOString().slice(0, 10),
      Open: Number(adjOpen.toFixed(digits)),
      High: Number(Math.max(high, adjOpen, adjClose).toFixed(digits)),
      Low: Number(Math.min(low, adjOpen, adjClose).toFixed(digits)),
      Close: Number(adjClose.toFixed(digits)),
      Volume: volume,
    });
    prevClose = adjClose;
    dateMs += 86400 * 1000;
  }

  return {
    name: `${ticker} OHLCV (respaldo sintético)`,
    source: `Serie OHLCV sintética reproducible · ${ticker} · n=${n}`,
    columns: ['periodo', 'fecha', 'Open', 'High', 'Low', 'Close', 'Volume'],
    numericColumns: ['periodo', 'Open', 'High', 'Low', 'Close', 'Volume'],
    rows,
    meta: { ticker, n, synthetic: 1 },
  };
}

export function computeSMASeries(values: (number | null)[], window: number): (number | null)[] {
  const w = Math.max(1, Math.round(window));
  const out: (number | null)[] = new Array(values.length).fill(null);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v !== null && Number.isFinite(v)) {
      sum += v;
      count += 1;
    }
    if (i >= w) {
      const old = values[i - w];
      if (old !== null && Number.isFinite(old)) {
        sum -= old;
        count -= 1;
      }
    }
    if (i >= w - 1 && count === w) {
      out[i] = sum / w;
    }
  }
  return out;
}

export function computeEMASeries(
  values: (number | null)[],
  span: number,
  adjust = false
): (number | null)[] {
  const s = Math.max(1, Math.round(span));
  const alpha = 2 / (s + 1);
  const out: (number | null)[] = new Array(values.length).fill(null);

  if (!adjust) {
    let ema: number | null = null;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (v === null || !Number.isFinite(v)) {
        out[i] = ema;
        continue;
      }
      ema = ema === null ? v : alpha * v + (1 - alpha) * ema;
      out[i] = ema;
    }
    return out;
  }

  // pandas ewm(span=s, adjust=True)
  const decay = 1 - alpha;
  let weightedSum = 0;
  let weightDen = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || !Number.isFinite(v)) {
      out[i] = weightDen > 0 ? weightedSum / weightDen : null;
      continue;
    }
    weightedSum = weightedSum * decay + v;
    weightDen = weightDen * decay + 1;
    out[i] = weightedSum / weightDen;
  }
  return out;
}

export function computeWilderRSISeries(
  closes: (number | null)[],
  window = 14
): (number | null)[] {
  const w = Math.max(2, Math.round(window));
  const alpha = 1 / w;
  const out: (number | null)[] = new Array(closes.length).fill(null);

  let avgGain: number | null = null;
  let avgLoss: number | null = null;
  let seedGain = 0;
  let seedLoss = 0;
  let seedCount = 0;

  for (let i = 1; i < closes.length; i++) {
    const prev = closes[i - 1];
    const cur = closes[i];
    if (prev === null || cur === null || !Number.isFinite(prev) || !Number.isFinite(cur)) continue;
    const diff = cur - prev;
    const gain = diff > 0 ? diff : 0;
    const loss = diff < 0 ? -diff : 0;

    if (avgGain === null || avgLoss === null) {
      seedGain += gain;
      seedLoss += loss;
      seedCount += 1;
      if (seedCount === w) {
        avgGain = seedGain / w;
        avgLoss = seedLoss / w;
        const rs = avgLoss === 0 ? Infinity : avgGain / avgLoss;
        out[i] = avgLoss === 0 ? (avgGain === 0 ? 50 : 100) : 100 - 100 / (1 + rs);
      }
    } else {
      avgGain = alpha * gain + (1 - alpha) * avgGain;
      avgLoss = alpha * loss + (1 - alpha) * avgLoss;
      const rs = avgLoss === 0 ? Infinity : avgGain / avgLoss;
      out[i] = avgLoss === 0 ? (avgGain === 0 ? 50 : 100) : 100 - 100 / (1 + rs);
    }
  }
  return out;
}

function computeRollingStd(values: (number | null)[], window: number): (number | null)[] {
  const w = Math.max(2, Math.round(window));
  const out: (number | null)[] = new Array(values.length).fill(null);
  for (let i = w - 1; i < values.length; i++) {
    let sum = 0;
    let valid = true;
    for (let j = i - w + 1; j <= i; j++) {
      const v = values[j];
      if (v === null || !Number.isFinite(v)) {
        valid = false;
        break;
      }
      sum += v;
    }
    if (!valid) continue;
    const m = sum / w;
    let ss = 0;
    for (let j = i - w + 1; j <= i; j++) {
      const d = (values[j] as number) - m;
      ss += d * d;
    }
    // Sample std (ddof=1), matching pandas .rolling(window).std()
    out[i] = Math.sqrt(ss / (w - 1));
  }
  return out;
}

function applyPostPolicies(
  baseRows: DataRow[],
  baseColumns: string[],
  generatedColumns: string[],
  numericGenerated: string[],
  nanPolicy: NANPolicy,
  antiLeakage: boolean
): { rows: DataRow[]; droppedWarmupRows: number; numericColumns: string[]; columns: string[] } {
  const cols = [...baseColumns];
  for (const gc of generatedColumns) {
    if (!cols.includes(gc)) cols.push(gc);
  }

  let working = baseRows.map((r) => ({ ...r }));

  // Anti-data-leakage: shift(1) every generated feature column so X_t only uses information up to t-1
  if (antiLeakage) {
    for (let i = working.length - 1; i >= 0; i--) {
      for (const gc of generatedColumns) {
        working[i][gc] = i === 0 ? null : working[i - 1][gc];
      }
    }
  }

  let droppedWarmupRows = 0;
  if (nanPolicy === 'bfill_warmup') {
    for (const gc of generatedColumns) {
      let firstValid: number | string | null = null;
      for (let i = 0; i < working.length; i++) {
        if (working[i][gc] !== null && working[i][gc] !== undefined) {
          firstValid = working[i][gc];
          break;
        }
      }
      if (firstValid !== null) {
        for (let i = 0; i < working.length; i++) {
          if (working[i][gc] === null || working[i][gc] === undefined) {
            working[i][gc] = firstValid;
          } else {
            break;
          }
        }
      }
    }
  } else if (nanPolicy === 'drop') {
    const kept = working.filter((r) =>
      generatedColumns.every((gc) => r[gc] !== null && r[gc] !== undefined)
    );
    droppedWarmupRows = working.length - kept.length;
    working = kept;
  } else {
    droppedWarmupRows = working.filter((r) =>
      generatedColumns.some((gc) => r[gc] === null || r[gc] === undefined)
    ).length;
  }

  const numSet = new Set<string>(numericGenerated);
  const numericColumns = cols.filter((c) => {
    if (numSet.has(c)) return true;
    const vals = working.map((r) => r[c]).filter((v) => v !== null && v !== undefined);
    if (vals.length === 0) return false;
    return vals.every((v) => typeof v === 'number' && Number.isFinite(v));
  });

  return { rows: working, droppedWarmupRows, numericColumns, columns: cols };
}

function getPolicyParams(p: NodeParams): { nanPolicy: NANPolicy; antiLeakage: boolean } {
  const rawNan = String(p.nan_policy ?? 'keep');
  const nanPolicy: NANPolicy =
    rawNan === 'drop' || rawNan === 'bfill_warmup' ? rawNan : 'keep';
  const antiLeakage = String(p.anti_leakage ?? 'off') === 'shift1';
  return { nanPolicy, antiLeakage };
}

function lastFinite(rows: DataRow[], col: string): number | null {
  for (let i = rows.length - 1; i >= 0; i--) {
    const v = rows[i][col];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return null;
}

export function computeTechnicalIndicator(
  kind: TANodeKind,
  ds: Dataset,
  params: NodeParams
): TechnicalAnalysisResult {
  if (ds.rows.length < 3) {
    throw new Error(`El conjunto de datos tiene muy pocas filas (${ds.rows.length}) para calcular ${TA_TOOL_CONTRACTS[kind].name}.`);
  }

  const { nanPolicy, antiLeakage } = getPolicyParams(params);
  const ohlcv = findOHLCVCols(ds);
  const showCandles = hasOHLCVColumns(ds);
  const notes: string[] = [];
  const baseRows = ds.rows.map((r) => ({ ...r }));
  let warmupPeriod = 0;
  let generatedColumns: string[] = [];
  let numericGenerated: string[] = [];
  let title = TA_TOOL_CONTRACTS[kind].name;
  let subtitle = '';
  let priceCol = ohlcv.close;
  let formulas: string[] = [];
  let summaryMetrics: TASummaryMetric[] = [];
  const overlayConfig: TechnicalAnalysisResult['overlayConfig'] = {
    showCandles,
    smaCols: [],
    emaCols: [],
  };

  if (antiLeakage) {
    notes.push('Anti-data leakage activo: se aplicó shift(1) explícito a todas las columnas generadas para que Xₜ no contenga información futura de t+1.');
  }

  switch (kind) {
    case 'simple_return': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const periods = Math.max(1, Math.min(252, Math.round(Number(params.periods ?? 1))));
      const prices = getNumArray(baseRows, priceCol);
      warmupPeriod = periods;
      generatedColumns = ['simple_return'];
      numericGenerated = ['simple_return'];
      for (let i = 0; i < baseRows.length; i++) {
        if (i < periods || prices[i] === null || prices[i - periods] === null || prices[i - periods] === 0) {
          baseRows[i].simple_return = null;
        } else {
          baseRows[i].simple_return = roundNum(((prices[i] as number) - (prices[i - periods] as number)) / (prices[i - periods] as number), 6);
        }
      }
      const valid = baseRows.map((r) => r.simple_return).filter((v): v is number => typeof v === 'number');
      const avg = valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : 0;
      const sd = valid.length > 1 ? Math.sqrt(valid.reduce((a, b) => a + (b - avg) ** 2, 0) / (valid.length - 1)) : 0;
      subtitle = `Rₜ = (Pₜ − Pₜ₋${periods}) / Pₜ₋${periods} sobre ${priceCol}`;
      formulas = [`Rₜ = (Pₜ − Pₜ₋${periods}) / Pₜ₋${periods}`];
      overlayConfig.returnCols = ['simple_return'];
      summaryMetrics = [
        { label: 'Rend. medio', value: `${(avg * 100).toFixed(3)}%`, tone: avg >= 0 ? 'positive' : 'negative' },
        { label: 'Volatilidad (DE)', value: `${(sd * 100).toFixed(3)}%` },
        { label: 'Último Rₜ', value: `${((lastFinite(baseRows, 'simple_return') ?? 0) * 100).toFixed(3)}%` },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'log_return': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const periods = Math.max(1, Math.min(252, Math.round(Number(params.periods ?? 1))));
      const prices = getNumArray(baseRows, priceCol);
      warmupPeriod = periods;
      generatedColumns = ['log_return'];
      numericGenerated = ['log_return'];
      for (let i = 0; i < baseRows.length; i++) {
        const cur = prices[i];
        const prev = i >= periods ? prices[i - periods] : null;
        if (i < periods || cur === null || prev === null || cur <= 0 || prev <= 0) {
          baseRows[i].log_return = null;
        } else {
          baseRows[i].log_return = roundNum(Math.log(cur / prev), 6);
        }
      }
      const valid = baseRows.map((r) => r.log_return).filter((v): v is number => typeof v === 'number');
      const avg = valid.length ? valid.reduce((a, b) => a + b, 0) / valid.length : 0;
      const sd = valid.length > 1 ? Math.sqrt(valid.reduce((a, b) => a + (b - avg) ** 2, 0) / (valid.length - 1)) : 0;
      subtitle = `rₜ = ln(Pₜ / Pₜ₋${periods}) sobre ${priceCol}`;
      formulas = [`rₜ = ln(Pₜ / Pₜ₋${periods})`, `Aditividad temporal: Σrᵢ = ln(Pₜ / P₀)`];
      overlayConfig.returnCols = ['log_return'];
      summaryMetrics = [
        { label: 'Media rₜ', value: `${(avg * 100).toFixed(3)}%`, tone: avg >= 0 ? 'positive' : 'negative' },
        { label: 'Volatilidad (DE)', value: `${(sd * 100).toFixed(3)}%` },
        { label: 'Suma total (RLA)', value: `${(valid.reduce((a, b) => a + b, 0) * 100).toFixed(2)}%`, tone: 'accent' },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'cumulative_return': {
      const retCol = findColumnCaseInsensitive(ds, String(params.return_col ?? 'simple_return'), ['log_return', ohlcv.close]);
      const baseValue = Math.max(0.01, Number(params.base_value ?? 1.0));
      const vals = getNumArray(baseRows, retCol);
      const isLog = retCol.toLowerCase().includes('log');
      const isPrice = retCol.toLowerCase() === ohlcv.close.toLowerCase();
      generatedColumns = ['cumulative_return', 'cumulative_equity'];
      numericGenerated = ['cumulative_return', 'cumulative_equity'];
      let prod = 1;
      let logSum = 0;
      let firstPrice: number | null = null;
      for (let i = 0; i < baseRows.length; i++) {
        const v = vals[i];
        if (v === null) {
          baseRows[i].cumulative_return = i > 0 ? baseRows[i - 1].cumulative_return : 0;
          baseRows[i].cumulative_equity = i > 0 ? baseRows[i - 1].cumulative_equity : baseValue;
          continue;
        }
        if (isPrice) {
          if (firstPrice === null && v > 0) firstPrice = v;
          const cr = firstPrice ? v / firstPrice - 1 : 0;
          baseRows[i].cumulative_return = roundNum(cr, 6);
          baseRows[i].cumulative_equity = roundNum(baseValue * (1 + cr), 4);
        } else if (isLog) {
          logSum += v;
          const cr = Math.exp(logSum) - 1;
          baseRows[i].cumulative_return = roundNum(cr, 6);
          baseRows[i].cumulative_equity = roundNum(baseValue * Math.exp(logSum), 4);
        } else {
          prod *= 1 + v;
          baseRows[i].cumulative_return = roundNum(prod - 1, 6);
          baseRows[i].cumulative_equity = roundNum(baseValue * prod, 4);
        }
      }
      const lastCR = lastFinite(baseRows, 'cumulative_return') ?? 0;
      const lastEq = lastFinite(baseRows, 'cumulative_equity') ?? baseValue;
      subtitle = `Capitalización geométrica sobre ${retCol} (base ${baseValue})`;
      formulas = ['CRₜ = ∏ᵢ₌₁ᵗ (1 + Rᵢ) − 1', `Equityₜ = ${baseValue} · (1 + CRₜ)`];
      overlayConfig.returnCols = ['cumulative_return'];
      summaryMetrics = [
        { label: 'Rend. acumulado', value: `${(lastCR * 100).toFixed(2)}%`, tone: lastCR >= 0 ? 'positive' : 'negative' },
        { label: 'Valor final', value: lastEq.toFixed(4), tone: 'accent' },
        { label: 'Base inicial', value: baseValue.toFixed(2) },
        { label: 'Columna origen', value: retCol },
      ];
      break;
    }

    case 'cumulative_log_return': {
      const mode = String(params.input_mode ?? 'log_return');
      const win = Math.max(0, Math.min(1000, Math.round(Number(params.window ?? 0))));
      const col = findColumnCaseInsensitive(
        ds,
        String(params.column ?? (mode === 'price' ? ohlcv.close : 'log_return')),
        ['log_return', ohlcv.close]
      );
      const rawVals = getNumArray(baseRows, col);
      // Compute step log returns if fed a price column
      const rVals: (number | null)[] =
        mode === 'price' || (!col.toLowerCase().includes('log') && !col.toLowerCase().includes('ret'))
          ? rawVals.map((v, i) => {
              if (i === 0 || v === null || rawVals[i - 1] === null || v <= 0 || (rawVals[i - 1] as number) <= 0) return null;
              return Math.log(v / (rawVals[i - 1] as number));
            })
          : rawVals;

      warmupPeriod = win > 0 ? win : 1;
      generatedColumns = ['rla', 'rla_simple_equiv'];
      numericGenerated = ['rla', 'rla_simple_equiv'];
      let running = 0;
      for (let i = 0; i < baseRows.length; i++) {
        if (win > 0) {
          if (i < win - 1) {
            baseRows[i].rla = null;
            baseRows[i].rla_simple_equiv = null;
            continue;
          }
          let s = 0;
          let count = 0;
          for (let j = i - win + 1; j <= i; j++) {
            const rv = rVals[j];
            if (rv !== null) {
              s += rv;
              count += 1;
            }
          }
          if (count === 0) {
            baseRows[i].rla = null;
            baseRows[i].rla_simple_equiv = null;
          } else {
            baseRows[i].rla = roundNum(s, 6);
            baseRows[i].rla_simple_equiv = roundNum(Math.exp(s) - 1, 6);
          }
        } else {
          const rv = rVals[i];
          if (rv !== null) running += rv;
          baseRows[i].rla = roundNum(running, 6);
          baseRows[i].rla_simple_equiv = roundNum(Math.exp(running) - 1, 6);
        }
      }
      const lastRLA = lastFinite(baseRows, 'rla') ?? 0;
      const lastEq = lastFinite(baseRows, 'rla_simple_equiv') ?? 0;
      subtitle = win > 0 ? `RLA móvil (${win} periodos) sobre ${col}` : `RLA acumulado total desde el inicio sobre ${col}`;
      formulas = ['RLAₜ = Σ rᵢ = ln(Pₜ / P₀)', 'CR_equiv = exp(RLAₜ) − 1'];
      overlayConfig.returnCols = ['rla', ...(ds.columns.includes('cumulative_return') ? ['cumulative_return'] : [])];
      summaryMetrics = [
        { label: 'RLA final', value: lastRLA.toFixed(5), tone: lastRLA >= 0 ? 'positive' : 'negative' },
        { label: 'Equiv. simple', value: `${(lastEq * 100).toFixed(2)}%`, tone: 'accent' },
        { label: 'Ventana', value: win > 0 ? `${win} períodos` : 'Acumulado total' },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'sma': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const win = Math.max(2, Math.min(300, Math.round(Number(params.window ?? 20))));
      const outCol = `sma_${win}`;
      const vals = computeSMASeries(getNumArray(baseRows, priceCol), win);
      warmupPeriod = win - 1;
      generatedColumns = [outCol];
      numericGenerated = [outCol];
      vals.forEach((v, i) => { baseRows[i][outCol] = roundNum(v, 4); });
      overlayConfig.smaCols = [outCol];
      subtitle = `Media móvil simple de ${win} períodos sobre ${priceCol}`;
      formulas = [`SMA(${win})ₜ = (1/${win}) · Σ Pₜ₋ᵢ`];
      summaryMetrics = [
        { label: `Última SMA(${win})`, value: (lastFinite(baseRows, outCol) ?? 0).toFixed(2), tone: 'accent' },
        { label: `Último ${priceCol}`, value: (lastFinite(baseRows, priceCol) ?? 0).toFixed(2) },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'ema': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const span = Math.max(2, Math.min(300, Math.round(Number(params.span ?? 12))));
      const adjust = String(params.adjust ?? 'false') === 'true';
      const outCol = `ema_${span}`;
      const vals = computeEMASeries(getNumArray(baseRows, priceCol), span, adjust);
      warmupPeriod = span - 1;
      generatedColumns = [outCol];
      numericGenerated = [outCol];
      vals.forEach((v, i) => { baseRows[i][outCol] = roundNum(v, 4); });
      overlayConfig.emaCols = [outCol];
      subtitle = `Media móvil exponencial (span=${span}, adjust=${adjust}) sobre ${priceCol}`;
      formulas = [`α = 2 / (${span} + 1) = ${(2 / (span + 1)).toFixed(4)}`, `EMAₜ = α·Pₜ + (1 − α)·EMAₜ₋₁`];
      summaryMetrics = [
        { label: `Última EMA(${span})`, value: (lastFinite(baseRows, outCol) ?? 0).toFixed(2), tone: 'accent' },
        { label: 'Factor α', value: (2 / (span + 1)).toFixed(4) },
        { label: 'Adjust', value: adjust ? 'true' : 'false' },
      ];
      break;
    }

    case 'ma_crossover': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const fastType: MAType = String(params.fast_type ?? 'EMA').toUpperCase() === 'SMA' ? 'SMA' : 'EMA';
      const slowType: MAType = String(params.slow_type ?? 'SMA').toUpperCase() === 'EMA' ? 'EMA' : 'SMA';
      const fastW = Math.max(2, Math.min(200, Math.round(Number(params.fast_window ?? 9))));
      const slowW = Math.max(fastW + 1, Math.min(300, Math.round(Number(params.slow_window ?? 21))));
      const prices = getNumArray(baseRows, priceCol);
      const fast = fastType === 'EMA' ? computeEMASeries(prices, fastW, false) : computeSMASeries(prices, fastW);
      const slow = slowType === 'EMA' ? computeEMASeries(prices, slowW, false) : computeSMASeries(prices, slowW);

      warmupPeriod = slowW;
      generatedColumns = ['ma_fast', 'ma_slow', 'ma_spread', 'ma_signal', 'ma_regime'];
      numericGenerated = [...generatedColumns];

      let golden = 0;
      let death = 0;
      let prevDiff: number | null = null;
      for (let i = 0; i < baseRows.length; i++) {
        const f = fast[i];
        const s = slow[i];
        if (f === null || s === null) {
          baseRows[i].ma_fast = f !== null ? roundNum(f, 4) : null;
          baseRows[i].ma_slow = null;
          baseRows[i].ma_spread = null;
          baseRows[i].ma_signal = 0;
          baseRows[i].ma_regime = 0;
          continue;
        }
        const spread = f - s;
        const regime = spread > 0 ? 1 : spread < 0 ? -1 : 0;
        let signal = 0;
        if (prevDiff !== null) {
          if (prevDiff <= 0 && spread > 0) { signal = 1; golden += 1; }
          else if (prevDiff >= 0 && spread < 0) { signal = -1; death += 1; }
        }
        prevDiff = spread;
        baseRows[i].ma_fast = roundNum(f, 4);
        baseRows[i].ma_slow = roundNum(s, 4);
        baseRows[i].ma_spread = roundNum(spread, 4);
        baseRows[i].ma_signal = signal;
        baseRows[i].ma_regime = regime;
      }

      if (fastType === 'EMA') overlayConfig.emaCols.push('ma_fast');
      else overlayConfig.smaCols.push('ma_fast');
      if (slowType === 'EMA') overlayConfig.emaCols.push('ma_slow');
      else overlayConfig.smaCols.push('ma_slow');
      overlayConfig.signalCol = 'ma_signal';

      const lastReg = lastFinite(baseRows, 'ma_regime') ?? 0;
      title = `Cruce ${fastType}(${fastW}) vs ${slowType}(${slowW})`;
      subtitle = `Combinación ${fastType}/${slowType} sobre ${priceCol} con señales Golden/Death Cross`;
      formulas = [
        `ma_spread = ${fastType}(${fastW}) − ${slowType}(${slowW})`,
        'ma_signal = 1 (Golden Cross), −1 (Death Cross), 0 (sin cruce)',
        'ma_regime = 1 si fast > slow, −1 si fast < slow',
      ];
      summaryMetrics = [
        { label: 'Golden Cross (+1)', value: String(golden), tone: 'positive' },
        { label: 'Death Cross (−1)', value: String(death), tone: 'negative' },
        { label: 'Régimen actual', value: lastReg === 1 ? 'Alcista (+1)' : lastReg === -1 ? 'Bajista (−1)' : 'Neutro', tone: lastReg === 1 ? 'positive' : lastReg === -1 ? 'negative' : 'neutral' },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'rsi': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const win = Math.max(2, Math.min(100, Math.round(Number(params.window ?? 14))));
      const overbought = Math.max(50, Math.min(95, Number(params.overbought ?? 70)));
      const oversold = Math.max(5, Math.min(50, Number(params.oversold ?? 30)));
      const vals = computeWilderRSISeries(getNumArray(baseRows, priceCol), win);
      warmupPeriod = win;
      const hasMaRegime = ds.columns.includes('ma_regime');
      generatedColumns = hasMaRegime ? ['rsi_value', 'rsi_state', 'rsi_filter_signal'] : ['rsi_value', 'rsi_state'];
      numericGenerated = hasMaRegime ? ['rsi_value', 'rsi_filter_signal'] : ['rsi_value'];

      let obCount = 0;
      let osCount = 0;
      for (let i = 0; i < baseRows.length; i++) {
        const rv = vals[i];
        if (rv === null) {
          baseRows[i].rsi_value = null;
          baseRows[i].rsi_state = null;
          if (hasMaRegime) baseRows[i].rsi_filter_signal = 0;
        } else {
          const state = rv >= overbought ? 'overbought' : rv <= oversold ? 'oversold' : 'neutral';
          if (state === 'overbought') obCount += 1;
          if (state === 'oversold') osCount += 1;
          baseRows[i].rsi_value = roundNum(rv, 2);
          baseRows[i].rsi_state = state;
          if (hasMaRegime) {
            const reg = Number(baseRows[i].ma_regime ?? 0);
            baseRows[i].rsi_filter_signal =
              reg === 1 && rv < overbought ? 1 : reg === -1 && rv > oversold ? -1 : 0;
          }
        }
      }
      overlayConfig.rsiCols = { value: 'rsi_value', overbought, oversold, state: 'rsi_state' };
      const lastR = lastFinite(baseRows, 'rsi_value') ?? 50;
      subtitle = `Suavizado de Wilder (α = 1/${win}) · Sobrecompra ≥ ${overbought}, Sobreventa ≤ ${oversold}`;
      formulas = [`RS = EMA_Wilder(Ganancia, ${win}) / EMA_Wilder(Pérdida, ${win})`, `RSI = 100 − 100 / (1 + RS)`];
      if (hasMaRegime) notes.push('Se detectó ma_regime en la entrada: se agregó rsi_filter_signal (Long=+1 si régimen alcista y RSI < sobrecompra; Short=-1 si bajista y RSI > sobreventa; Stay=0).');
      summaryMetrics = [
        { label: `Último RSI(${win})`, value: lastR.toFixed(2), tone: lastR >= overbought ? 'negative' : lastR <= oversold ? 'positive' : 'accent' },
        { label: 'Días sobrecompra', value: String(obCount), tone: 'negative' },
        { label: 'Días sobreventa', value: String(osCount), tone: 'positive' },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'macd': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const fastP = Math.max(2, Math.min(100, Math.round(Number(params.fast_period ?? 12))));
      const slowP = Math.max(fastP + 1, Math.min(200, Math.round(Number(params.slow_period ?? 26))));
      const sigP = Math.max(2, Math.min(100, Math.round(Number(params.signal_period ?? 9))));
      const prices = getNumArray(baseRows, priceCol);
      const emaFast = computeEMASeries(prices, fastP, false);
      const emaSlow = computeEMASeries(prices, slowP, false);
      const macdLine: (number | null)[] = prices.map((_, i) =>
        emaFast[i] !== null && emaSlow[i] !== null ? (emaFast[i] as number) - (emaSlow[i] as number) : null
      );
      const macdSignal = computeEMASeries(macdLine, sigP, false);
      warmupPeriod = slowP + sigP - 2;
      generatedColumns = ['macd_line', 'macd_signal', 'macd_hist', 'macd_cross'];
      numericGenerated = [...generatedColumns];

      let bull = 0;
      let bear = 0;
      let prevHist: number | null = null;
      for (let i = 0; i < baseRows.length; i++) {
        const l = macdLine[i];
        const s = macdSignal[i];
        if (l === null || s === null) {
          baseRows[i].macd_line = null;
          baseRows[i].macd_signal = null;
          baseRows[i].macd_hist = null;
          baseRows[i].macd_cross = 0;
          continue;
        }
        const h = l - s;
        let cross = 0;
        if (prevHist !== null) {
          if (prevHist <= 0 && h > 0) { cross = 1; bull += 1; }
          else if (prevHist >= 0 && h < 0) { cross = -1; bear += 1; }
        }
        prevHist = h;
        baseRows[i].macd_line = roundNum(l, 4);
        baseRows[i].macd_signal = roundNum(s, 4);
        baseRows[i].macd_hist = roundNum(h, 4);
        baseRows[i].macd_cross = cross;
      }
      overlayConfig.macdCols = { line: 'macd_line', signal: 'macd_signal', hist: 'macd_hist', cross: 'macd_cross' };
      subtitle = `MACD(${fastP}, ${slowP}, ${sigP}) sobre ${priceCol}`;
      formulas = [
        `MACD = EMA(${fastP}) − EMA(${slowP})`,
        `Signal = EMA(MACD, ${sigP})`,
        'Hist = MACD − Signal',
      ];
      summaryMetrics = [
        { label: 'MACD actual', value: (lastFinite(baseRows, 'macd_line') ?? 0).toFixed(4), tone: 'accent' },
        { label: 'Histograma', value: (lastFinite(baseRows, 'macd_hist') ?? 0).toFixed(4) },
        { label: 'Cruces alcistas', value: String(bull), tone: 'positive' },
        { label: 'Cruces bajistas', value: String(bear), tone: 'negative' },
      ];
      break;
    }

    case 'bollinger_bands': {
      priceCol = findColumnCaseInsensitive(ds, String(params.column ?? ohlcv.close), [ohlcv.close]);
      const win = Math.max(2, Math.min(200, Math.round(Number(params.window ?? 20))));
      const numStd = Math.max(0.5, Math.min(5, Number(params.num_std ?? 2.0)));
      const prices = getNumArray(baseRows, priceCol);
      const mid = computeSMASeries(prices, win);
      const sd = computeRollingStd(prices, win);
      warmupPeriod = win - 1;
      generatedColumns = ['bb_middle', 'bb_upper', 'bb_lower', 'bb_width', 'bb_pct_b'];
      numericGenerated = [...generatedColumns];
      for (let i = 0; i < baseRows.length; i++) {
        const m = mid[i];
        const s = sd[i];
        const p = prices[i];
        if (m === null || s === null || p === null) {
          baseRows[i].bb_middle = null;
          baseRows[i].bb_upper = null;
          baseRows[i].bb_lower = null;
          baseRows[i].bb_width = null;
          baseRows[i].bb_pct_b = null;
          continue;
        }
        const upper = m + numStd * s;
        const lower = m - numStd * s;
        const bw = m !== 0 ? (upper - lower) / m : 0;
        const pctB = upper - lower !== 0 ? (p - lower) / (upper - lower) : 0.5;
        baseRows[i].bb_middle = roundNum(m, 4);
        baseRows[i].bb_upper = roundNum(upper, 4);
        baseRows[i].bb_lower = roundNum(lower, 4);
        baseRows[i].bb_width = roundNum(bw, 5);
        baseRows[i].bb_pct_b = roundNum(pctB, 4);
      }
      overlayConfig.bbCols = { upper: 'bb_upper', middle: 'bb_middle', lower: 'bb_lower', width: 'bb_width', pctB: 'bb_pct_b' };
      subtitle = `Bandas de Bollinger (${win}, ${numStd}σ) sobre ${priceCol}`;
      formulas = [
        `Upper/Lower = SMA(${win}) ± ${numStd}·σ`,
        'bb_width = (Upper − Lower) / Middle',
        'bb_pct_b = (Close − Lower) / (Upper − Lower)',
      ];
      summaryMetrics = [
        { label: '%B actual', value: (lastFinite(baseRows, 'bb_pct_b') ?? 0).toFixed(3), tone: 'accent' },
        { label: 'Ancho banda', value: `${((lastFinite(baseRows, 'bb_width') ?? 0) * 100).toFixed(2)}%` },
        { label: 'Banda superior', value: (lastFinite(baseRows, 'bb_upper') ?? 0).toFixed(2) },
        { label: 'Banda inferior', value: (lastFinite(baseRows, 'bb_lower') ?? 0).toFixed(2) },
      ];
      break;
    }

    case 'vwap': {
      const win = Math.max(0, Math.min(252, Math.round(Number(params.window ?? 20))));
      const highs = getNumArray(baseRows, ohlcv.high);
      const lows = getNumArray(baseRows, ohlcv.low);
      const closes = getNumArray(baseRows, ohlcv.close);
      const vols = ohlcv.volume ? getNumArray(baseRows, ohlcv.volume) : baseRows.map(() => 1);
      if (!ohlcv.volume) notes.push('No se encontró columna Volume; se utilizó ponderación uniforme (1) como aproximación.');
      warmupPeriod = win > 0 ? win - 1 : 0;
      generatedColumns = ['typical_price', 'vwap', 'vwap_dist_pct'];
      numericGenerated = [...generatedColumns];

      const tp: (number | null)[] = baseRows.map((_, i) => {
        const h = highs[i]; const l = lows[i]; const c = closes[i];
        return h !== null && l !== null && c !== null ? (h + l + c) / 3 : null;
      });
      let cumPV = 0;
      let cumV = 0;
      for (let i = 0; i < baseRows.length; i++) {
        const tpi = tp[i];
        const vi = vols[i];
        const ci = closes[i];
        baseRows[i].typical_price = roundNum(tpi, 4);
        let vw: number | null = null;
        if (win > 0) {
          if (i >= win - 1) {
            let pv = 0; let sv = 0;
            for (let j = i - win + 1; j <= i; j++) {
              if (tp[j] !== null && vols[j] !== null && (vols[j] as number) >= 0) {
                pv += (tp[j] as number) * (vols[j] as number);
                sv += vols[j] as number;
              }
            }
            vw = sv > 0 ? pv / sv : null;
          }
        } else {
          if (tpi !== null && vi !== null && vi >= 0) {
            cumPV += tpi * vi;
            cumV += vi;
          }
          vw = cumV > 0 ? cumPV / cumV : null;
        }
        baseRows[i].vwap = roundNum(vw, 4);
        baseRows[i].vwap_dist_pct = vw !== null && vw > 0 && ci !== null ? roundNum(((ci - vw) / vw) * 100, 3) : null;
      }
      overlayConfig.vwapCol = 'vwap';
      subtitle = win > 0 ? `VWAP móvil de ${win} períodos (precio típico ponderado por volumen)` : 'VWAP acumulado desde el inicio de la serie';
      formulas = ['P_typical = (High + Low + Close) / 3', 'VWAP = Σ(P_typical · Volume) / Σ(Volume)'];
      summaryMetrics = [
        { label: 'VWAP actual', value: (lastFinite(baseRows, 'vwap') ?? 0).toFixed(2), tone: 'accent' },
        { label: 'Dist. vs Close', value: `${(lastFinite(baseRows, 'vwap_dist_pct') ?? 0).toFixed(2)}%` },
        { label: 'Ventana', value: win > 0 ? `${win} períodos` : 'Acumulado' },
        { label: 'Warmup', value: `${warmupPeriod} filas` },
      ];
      break;
    }

    case 'volume_indicators': {
      const volW = Math.max(2, Math.min(200, Math.round(Number(params.vol_window ?? 20))));
      const mfiW = Math.max(2, Math.min(100, Math.round(Number(params.mfi_window ?? 14))));
      const spikeThr = Math.max(1.0, Math.min(5.0, Number(params.spike_threshold ?? 1.5)));
      const highs = getNumArray(baseRows, ohlcv.high);
      const lows = getNumArray(baseRows, ohlcv.low);
      const closes = getNumArray(baseRows, ohlcv.close);
      const vols = ohlcv.volume ? getNumArray(baseRows, ohlcv.volume) : baseRows.map(() => 1000);
      if (!ohlcv.volume) notes.push('No se encontró columna Volume; se empleó un volumen constante de referencia.');
      const volSma = computeSMASeries(vols, volW);
      const tp = baseRows.map((_, i) =>
        highs[i] !== null && lows[i] !== null && closes[i] !== null
          ? ((highs[i] as number) + (lows[i] as number) + (closes[i] as number)) / 3
          : null
      );
      warmupPeriod = Math.max(volW - 1, mfiW);
      generatedColumns = ['obv', 'vol_sma', 'vol_ratio', 'mfi', 'cmf', 'vol_spike'];
      numericGenerated = [...generatedColumns];

      let obv = 0;
      let spikes = 0;
      for (let i = 0; i < baseRows.length; i++) {
        const c = closes[i];
        const prevC = i > 0 ? closes[i - 1] : null;
        const v = vols[i] ?? 0;
        if (i > 0 && c !== null && prevC !== null) {
          if (c > prevC) obv += v;
          else if (c < prevC) obv -= v;
        }
        const vs = volSma[i];
        const vr = vs !== null && vs > 0 ? v / vs : null;
        const spike = vr !== null && vr >= spikeThr ? 1 : 0;
        if (spike === 1) spikes += 1;

        // Money Flow Index (MFI)
        let mfi: number | null = null;
        if (i >= mfiW) {
          let posMF = 0;
          let negMF = 0;
          for (let j = i - mfiW + 1; j <= i; j++) {
            const tpCur = tp[j];
            const tpPrev = j > 0 ? tp[j - 1] : null;
            const vj = vols[j] ?? 0;
            if (tpCur === null || tpPrev === null) continue;
            const mf = tpCur * vj;
            if (tpCur > tpPrev) posMF += mf;
            else if (tpCur < tpPrev) negMF += mf;
          }
          mfi = negMF === 0 ? (posMF === 0 ? 50 : 100) : 100 - 100 / (1 + posMF / negMF);
        }

        // Chaikin Money Flow (CMF)
        let cmf: number | null = null;
        if (i >= volW - 1) {
          let mfvSum = 0;
          let vSum = 0;
          for (let j = i - volW + 1; j <= i; j++) {
            const h = highs[j]; const l = lows[j]; const cj = closes[j]; const vj = vols[j] ?? 0;
            if (h === null || l === null || cj === null) continue;
            const mfm = h - l !== 0 ? (cj - l - (h - cj)) / (h - l) : 0;
            mfvSum += mfm * vj;
            vSum += vj;
          }
          cmf = vSum > 0 ? mfvSum / vSum : 0;
        }

        baseRows[i].obv = Math.round(obv);
        baseRows[i].vol_sma = vs !== null ? Math.round(vs) : null;
        baseRows[i].vol_ratio = roundNum(vr, 3);
        baseRows[i].mfi = roundNum(mfi, 2);
        baseRows[i].cmf = roundNum(cmf, 4);
        baseRows[i].vol_spike = spike;
      }
      overlayConfig.volumeCols = {
        volume: ohlcv.volume || 'vol_sma',
        sma: 'vol_sma',
        ratio: 'vol_ratio',
        obv: 'obv',
        mfi: 'mfi',
        cmf: 'cmf',
      };
      subtitle = `OBV, Vol Ratio (SMA ${volW}, pico ≥ ${spikeThr}×), MFI(${mfiW}) y CMF(${volW})`;
      formulas = ['Vol Ratio = Volumeₜ / SMA(Volume, w)', 'MFI = 100 − 100 / (1 + MF⁺ / MF⁻)', 'CMF = Σ(MFM·Vol) / Σ(Vol)'];
      summaryMetrics = [
        { label: 'Picos volumen', value: String(spikes), tone: 'accent' },
        { label: 'Vol Ratio actual', value: `${(lastFinite(baseRows, 'vol_ratio') ?? 1).toFixed(2)}×` },
        { label: 'MFI actual', value: (lastFinite(baseRows, 'mfi') ?? 50).toFixed(1) },
        { label: 'CMF actual', value: (lastFinite(baseRows, 'cmf') ?? 0).toFixed(3) },
      ];
      break;
    }

    case 'candlestick_patterns': {
      const dojiThr = Math.max(0.01, Math.min(0.35, Number(params.doji_threshold ?? 0.1)));
      const opens = getNumArray(baseRows, ohlcv.open);
      const highs = getNumArray(baseRows, ohlcv.high);
      const lows = getNumArray(baseRows, ohlcv.low);
      const closes = getNumArray(baseRows, ohlcv.close);
      warmupPeriod = 2;
      generatedColumns = [
        'candle_body',
        'upper_shadow',
        'lower_shadow',
        'body_to_range_ratio',
        'pat_doji',
        'pat_hammer',
        'pat_inverted_hammer',
        'pat_shooting_star',
        'pat_engulfing',
        'pat_morning_star',
        'pat_evening_star',
        'candle_signal',
      ];
      numericGenerated = [...generatedColumns];

      let countDoji = 0;
      let countHammer = 0;
      let countEngulf = 0;
      let countStar = 0;
      for (let i = 0; i < baseRows.length; i++) {
        const o = opens[i]; const h = highs[i]; const l = lows[i]; const c = closes[i];
        if (o === null || h === null || l === null || c === null) {
          for (const gc of generatedColumns) baseRows[i][gc] = null;
          continue;
        }
        const range = Math.max(1e-9, h - l);
        const body = Math.abs(c - o);
        const upperShadow = h - Math.max(o, c);
        const lowerShadow = Math.min(o, c) - l;
        const ratio = body / range;

        const isDoji = ratio <= dojiThr ? 1 : 0;
        const isHammer = lowerShadow >= 2 * body && upperShadow <= 0.6 * body && body > 0 && c >= o ? 1 : 0;
        const isInvHammer = upperShadow >= 2 * body && lowerShadow <= 0.6 * body && body > 0 && i > 0 && (closes[i - 1] ?? c) > c ? 1 : 0;
        const isShootingStar = upperShadow >= 2 * body && lowerShadow <= 0.6 * body && body > 0 && c <= o && i > 0 && (closes[i - 1] ?? c) < c ? -1 : 0;

        let engulfing = 0;
        if (i >= 1 && opens[i - 1] !== null && closes[i - 1] !== null) {
          const po = opens[i - 1] as number;
          const pc = closes[i - 1] as number;
          if (pc < po && c > o && o <= pc && c >= po) engulfing = 1; // Bullish engulfing
          else if (pc > po && c < o && o >= pc && c <= po) engulfing = -1; // Bearish engulfing
        }

        let morningStar = 0;
        let eveningStar = 0;
        if (i >= 2 && opens[i - 2] !== null && closes[i - 2] !== null && opens[i - 1] !== null && closes[i - 1] !== null && highs[i - 1] !== null && lows[i - 1] !== null) {
          const o2 = opens[i - 2] as number; const c2 = closes[i - 2] as number;
          const o1 = opens[i - 1] as number; const c1 = closes[i - 1] as number;
          const r1 = Math.max(1e-9, (highs[i - 1] as number) - (lows[i - 1] as number));
          const smallMid = Math.abs(c1 - o1) / r1 <= 0.35;
          const mid2 = (o2 + c2) / 2;
          if (c2 < o2 && smallMid && c > o && c > mid2) morningStar = 1;
          if (c2 > o2 && smallMid && c < o && c < mid2) eveningStar = -1;
        }

        const signal =
          engulfing !== 0 ? engulfing :
          morningStar !== 0 ? 1 :
          eveningStar !== 0 ? -1 :
          isHammer !== 0 ? 1 :
          isShootingStar !== 0 ? -1 :
          isInvHammer !== 0 ? 1 : 0;

        if (isDoji) countDoji += 1;
        if (isHammer || isInvHammer) countHammer += 1;
        if (engulfing !== 0) countEngulf += 1;
        if (morningStar !== 0 || eveningStar !== 0 || isShootingStar !== 0) countStar += 1;

        baseRows[i].candle_body = roundNum(c - o, 4);
        baseRows[i].upper_shadow = roundNum(upperShadow, 4);
        baseRows[i].lower_shadow = roundNum(lowerShadow, 4);
        baseRows[i].body_to_range_ratio = roundNum(ratio, 4);
        baseRows[i].pat_doji = isDoji;
        baseRows[i].pat_hammer = isHammer;
        baseRows[i].pat_inverted_hammer = isInvHammer;
        baseRows[i].pat_shooting_star = isShootingStar;
        baseRows[i].pat_engulfing = engulfing;
        baseRows[i].pat_morning_star = morningStar;
        baseRows[i].pat_evening_star = eveningStar;
        baseRows[i].candle_signal = signal;
      }
      overlayConfig.signalCol = 'candle_signal';
      overlayConfig.patternCols = ['pat_doji', 'pat_hammer', 'pat_inverted_hammer', 'pat_shooting_star', 'pat_engulfing', 'pat_morning_star', 'pat_evening_star'];
      subtitle = `Detección vectorizada de patrones y anatomía OHLC (Doji ≤ ${(dojiThr * 100).toFixed(0)}%)`;
      formulas = ['body_to_range_ratio = |C − O| / (H − L)', 'Señales: +1 (alcista), −1 (bajista), 0 (neutro)'];
      summaryMetrics = [
        { label: 'Doji', value: String(countDoji) },
        { label: 'Hammer / Inv.', value: String(countHammer), tone: 'positive' },
        { label: 'Engulfing', value: String(countEngulf), tone: 'accent' },
        { label: 'Stars / Shooting', value: String(countStar), tone: 'negative' },
      ];
      break;
    }
  }

  // Carry forward existing chart overlays if chaining multiple TA nodes in a pipeline
  if (ds.columns.includes('ma_fast') && overlayConfig.emaCols.length === 0 && overlayConfig.smaCols.length === 0) {
    overlayConfig.emaCols.push('ma_fast');
  }
  if (ds.columns.includes('ma_slow') && !overlayConfig.smaCols.includes('ma_slow')) {
    overlayConfig.smaCols.push('ma_slow');
  }
  if (ds.columns.includes('bb_upper') && !overlayConfig.bbCols) {
    overlayConfig.bbCols = { upper: 'bb_upper', middle: 'bb_middle', lower: 'bb_lower', width: 'bb_width', pctB: 'bb_pct_b' };
  }
  if (ds.columns.includes('vwap') && !overlayConfig.vwapCol) {
    overlayConfig.vwapCol = 'vwap';
  }
  if (ds.columns.includes('rsi_value') && !overlayConfig.rsiCols) {
    overlayConfig.rsiCols = { value: 'rsi_value', overbought: 70, oversold: 30, state: 'rsi_state' };
  }
  if (ds.columns.includes('macd_line') && !overlayConfig.macdCols) {
    overlayConfig.macdCols = { line: 'macd_line', signal: 'macd_signal', hist: 'macd_hist', cross: 'macd_cross' };
  }
  if (ds.columns.includes('obv') && !overlayConfig.volumeCols) {
    overlayConfig.volumeCols = { volume: ohlcv.volume || 'vol_sma', sma: 'vol_sma', ratio: 'vol_ratio', obv: 'obv', mfi: 'mfi', cmf: 'cmf' };
  }

  const applied = applyPostPolicies(
    baseRows,
    ds.columns,
    generatedColumns,
    numericGenerated,
    nanPolicy,
    antiLeakage
  );

  const enrichedDataset: Dataset = {
    name: `${ds.name} → ${title}`,
    source: `${ds.source} · ${title}`,
    columns: applied.columns,
    numericColumns: applied.numericColumns,
    rows: applied.rows,
    meta: {
      ...(ds.meta ?? {}),
      warmup: warmupPeriod,
      droppedWarmupRows: applied.droppedWarmupRows,
      antiLeakage: antiLeakage ? 1 : 0,
    },
  };

  return {
    kind,
    title,
    subtitle,
    dataset: enrichedDataset,
    warmupPeriod,
    droppedWarmupRows: applied.droppedWarmupRows,
    nanPolicy,
    antiLeakageApplied: antiLeakage,
    generatedColumns,
    priceCol,
    summaryMetrics,
    formulas,
    notes,
    overlayConfig,
  };
}
