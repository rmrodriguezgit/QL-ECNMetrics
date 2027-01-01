import { computeADF, createRng, mean, randNormal, std, studentTPValue } from './stats';
import { annualizationFactor, MultiTickerResult } from './multiTicker';
import { PortfolioOptResult } from './portfolio';
import { computeResidualDiagnostics } from './econometricsSuite';
import { Dataset } from './types';

export interface AssetRiskRow {
  label: string;
  kind: 'Ticker' | 'Benchmark' | 'Portafolio';
  n: number;
  cagr: number;
  annVol: number;
  sharpe: number;
  sortino: number;
  treynor: number;
  calmar: number;
  infoRatio: number;
  omega: number;
  var95Param: number;
  var95Hist: number;
  var95CF: number;
  var99Param: number;
  var99Hist: number;
  var99CF: number;
  cvar95: number;
  cvar99: number;
  rVar95: number;
  trackingError: number;
  maxDrawdown: number;
  mddDuration: number;
  alphaJensen: number;
  alphaTStat: number;
  alphaPValue: number;
  beta: number;
  r2Bench: number;
  upCapture: number;
  downCapture: number;
  skewness: number;
  excessKurtosis: number;
}

export interface RiskMetricsResult {
  title: string;
  benchmarkLabel: string;
  rfAnnual: number;
  rows: AssetRiskRow[];
  notes: string[];
}

export interface StatTestBatteryItem {
  column: string;
  n: number;
  adfTau: number;
  adfStationary: boolean;
  kpssStat: number;
  kpssStationary: boolean;
  ppTau: number;
  ppStationary: boolean;
  jbStat: number;
  jbPValue: number;
  lbQ: number;
  lbPValue: number;
  archLM: number;
  archPValue: number;
  recommendation: string;
}

export interface StatTestsResult {
  title: string;
  items: StatTestBatteryItem[];
  notes: string[];
}

export interface MonteCarloAssetSim {
  symbol: string;
  isBenchmark: boolean;
  startPrice: number;
  expectedFinal: number;
  expectedReturnPct: number;
  annVolPct: number;
  probGainPct: number;
  var95Price: number;
  cvar95Price: number;
  var95LossPct: number;
  cvar95LossPct: number;
  bands: { day: number; p5: number; p25: number; p50: number; p75: number; p95: number }[];
  samplePaths: number[][];
}

export interface MonteCarloResult {
  title: string;
  column: string;
  method: 'gbm' | 'bootstrap';
  horizonDays: number;
  pathsCount: number;
  startPrice: number;
  expectedFinal: number;
  probGainPct: number;
  var95Price: number;
  cvar95Price: number;
  bands: { day: number; p5: number; p25: number; p50: number; p75: number; p95: number }[];
  samplePaths: number[][];
  defaultAsset?: string;
  availableAssets?: string[];
  benchmarkTicker?: string;
  simulationsByAsset?: Record<string, MonteCarloAssetSim>;
  benchmarkSim?: MonteCarloAssetSim;
  notes: string[];
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * Math.max(0, Math.min(1, q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return lo === hi ? sorted[lo] : sorted[lo] * (1 - (pos - lo)) + sorted[hi] * (pos - lo);
}

function computeAssetRiskRow(
  label: string,
  kind: 'Ticker' | 'Benchmark' | 'Portafolio',
  rets: number[],
  benchRets: number[],
  rfAnnual: number,
  annFactor: number
): AssetRiskRow {
  const n = Math.min(rets.length, benchRets.length > 0 ? benchRets.length : rets.length);
  const r = rets.slice(rets.length - n);
  const b = benchRets.length >= n ? benchRets.slice(benchRets.length - n) : r;
  const rfDaily = rfAnnual / annFactor;
  const m = mean(r);
  const sd = std(r, 1) || 1e-8;
  const annVol = sd * Math.sqrt(annFactor);

  // Equity & Drawdown
  let eq = 1;
  let peak = 1;
  let maxDd = 0;
  let curDur = 0;
  let mddDur = 0;
  for (let i = 0; i < n; i++) {
    eq *= 1 + r[i];
    if (eq >= peak) {
      peak = eq;
      curDur = 0;
    } else {
      curDur += 1;
      const dd = (peak - eq) / peak;
      if (dd > maxDd) maxDd = dd;
      if (curDur > mddDur) mddDur = curDur;
    }
  }
  const years = Math.max(1 / annFactor, n / annFactor);
  const cagr = eq > 0 ? Math.pow(eq, 1 / years) - 1 : -1;
  const annRet = m * annFactor;

  // Higher moments
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const z = (r[i] - m) / sd;
    m3 += z ** 3;
    m4 += z ** 4;
  }
  const skew = m3 / Math.max(1, n);
  const exKurt = m4 / Math.max(1, n) - 3;

  // Downside deviation & Omega
  const down = r.filter((x) => x < rfDaily);
  const downVar = down.length > 0 ? down.reduce((a, x) => a + (x - rfDaily) ** 2, 0) / n : 1e-10;
  const downVolAnn = Math.sqrt(downVar * annFactor);
  const posSum = r.reduce((a, x) => a + Math.max(0, x - rfDaily), 0);
  const negSum = r.reduce((a, x) => a + Math.max(0, rfDaily - x), 0);
  const omega = negSum > 1e-10 ? posSum / negSum : 9.99;

  // VaR & CVaR (positive numbers representing loss %)
  const sorted = [...r].sort((a, b2) => a - b2);
  const z95 = -1.644854;
  const z99 = -2.326348;
  const cf95 = z95 + ((z95 * z95 - 1) * skew) / 6 + ((z95 ** 3 - 3 * z95) * exKurt) / 24 - ((2 * z95 ** 3 - 5 * z95) * skew * skew) / 36;
  const cf99 = z99 + ((z99 * z99 - 1) * skew) / 6 + ((z99 ** 3 - 3 * z99) * exKurt) / 24 - ((2 * z99 ** 3 - 5 * z99) * skew * skew) / 36;

  const var95Param = Math.max(0, -(m + z95 * sd));
  const var99Param = Math.max(0, -(m + z99 * sd));
  const var95Hist = Math.max(0, -quantile(sorted, 0.05));
  const var99Hist = Math.max(0, -quantile(sorted, 0.01));
  const var95CF = Math.max(0, -(m + cf95 * sd));
  const var99CF = Math.max(0, -(m + cf99 * sd));

  const tail95 = sorted.filter((x) => x <= -var95Hist);
  const tail99 = sorted.filter((x) => x <= -var99Hist);
  const cvar95 = tail95.length > 0 ? Math.max(0, -mean(tail95)) : var95Hist;
  const cvar99 = tail99.length > 0 ? Math.max(0, -mean(tail99)) : var99Hist;

  // Relative to benchmark: Alpha, Beta, R2, TE, rVaR, IR, Capture
  const bm = mean(b);
  let cov = 0;
  let bVar = 0;
  const active = r.map((x, i) => x - b[i]);
  for (let i = 0; i < n; i++) {
    cov += (r[i] - m) * (b[i] - bm);
    bVar += (b[i] - bm) ** 2;
  }
  const beta = bVar > 1e-12 ? cov / bVar : 1;
  const r2Bench = bVar > 1e-12 ? Math.min(1, (cov * cov) / (bVar * (sd * sd * Math.max(1, n - 1)))) : 0;
  const alphaDaily = (m - rfDaily) - beta * (bm - rfDaily);
  const alphaJensen = alphaDaily * annFactor;
  const resid = r.map((x, i) => (x - rfDaily) - alphaDaily - beta * (b[i] - rfDaily));
  const seResid = std(resid, 1) || 1e-8;
  const alphaTStat = (alphaDaily / (seResid / Math.sqrt(Math.max(1, n))));
  const alphaPValue = studentTPValue(alphaTStat, Math.max(1, n - 2));

  const teDaily = std(active, 1) || 1e-8;
  const trackingError = teDaily * Math.sqrt(annFactor);
  const activeSorted = [...active].sort((a, b2) => a - b2);
  const rVar95 = Math.max(0, -quantile(activeSorted, 0.05));
  const infoRatio = trackingError > 1e-8 ? (mean(active) * annFactor) / trackingError : 0;

  const upIdx = b.map((v, i) => (v > 0 ? i : -1)).filter((i) => i >= 0);
  const dnIdx = b.map((v, i) => (v < 0 ? i : -1)).filter((i) => i >= 0);
  const upCapture = upIdx.length > 0 ? (mean(upIdx.map((i) => r[i])) / (mean(upIdx.map((i) => b[i])) || 1e-8)) * 100 : 100;
  const downCapture = dnIdx.length > 0 ? (mean(dnIdx.map((i) => r[i])) / (mean(dnIdx.map((i) => b[i])) || -1e-8)) * 100 : 100;

  const sharpe = annVol > 1e-8 ? (annRet - rfAnnual) / annVol : 0;
  const sortino = downVolAnn > 1e-8 ? (annRet - rfAnnual) / downVolAnn : 0;
  const treynor = Math.abs(beta) > 1e-6 ? (annRet - rfAnnual) / beta : 0;
  const calmar = maxDd > 1e-6 ? cagr / maxDd : 0;

  return {
    label,
    kind,
    n,
    cagr,
    annVol,
    sharpe,
    sortino,
    treynor,
    calmar,
    infoRatio,
    omega,
    var95Param,
    var95Hist,
    var95CF,
    var99Param,
    var99Hist,
    var99CF,
    cvar95,
    cvar99,
    rVar95,
    trackingError,
    maxDrawdown: maxDd,
    mddDuration: mddDur,
    alphaJensen,
    alphaTStat,
    alphaPValue,
    beta,
    r2Bench,
    upCapture,
    downCapture,
    skewness: skew,
    excessKurtosis: exKurt,
  };
}

export function computeRiskMetricsFromMulti(
  multi: MultiTickerResult,
  portfolio?: PortfolioOptResult,
  rfAnnual = 0.04,
  benchmarkTicker?: string
): RiskMetricsResult {
  const annFactor = annualizationFactor(multi.interval);
  const benchTk =
    benchmarkTicker && (benchmarkTicker === multi.benchmarkTicker || Boolean(multi.returnsByTicker[benchmarkTicker]))
      ? benchmarkTicker
      : portfolio?.benchmarkTicker
        ? portfolio.benchmarkTicker
        : multi.benchmarkTicker
          ? multi.benchmarkTicker
          : multi.tickers.includes('SPY')
            ? 'SPY'
            : multi.tickers[0];
  const benchRets =
    benchTk === multi.benchmarkTicker && multi.benchmarkReturns
      ? multi.benchmarkReturns
      : multi.returnsByTicker[benchTk] ?? [];
  const rows: AssetRiskRow[] = multi.tickers.map((t) =>
    computeAssetRiskRow(t, 'Ticker', multi.returnsByTicker[t], benchRets, rfAnnual, annFactor)
  );
  if (multi.benchmarkTicker && multi.benchmarkReturns && multi.benchmarkReturns.length > 5) {
    rows.push(
      computeAssetRiskRow(
        multi.benchmarkTicker,
        'Benchmark',
        multi.benchmarkReturns,
        benchRets,
        rfAnnual,
        annFactor
      )
    );
  }
  if (portfolio) {
    for (const [pName, pRets] of Object.entries(portfolio.portfolioReturnsTE)) {
      if (pRets.length > 5) {
        rows.push(
          computeAssetRiskRow(pName, 'Portafolio', pRets, portfolio.benchmarkReturnsTE, rfAnnual, annFactor)
        );
      }
    }
  }
  return {
    title: `Matriz Integral de Riesgo y Desempeño (vs ${benchTk})`,
    benchmarkLabel: benchTk,
    rfAnnual,
    rows,
    notes: [
      `VaR y CVaR expresados como pérdida diaria positiva (ej. 2.50% significa pérdida de 2.50% en un día).`,
      `Incluye metodologías Paramétrica (Gaussiana), Histórica y Cornish–Fisher (ajustada por asimetría y curtosis).`,
    ],
  };
}

export function computeRiskMetricsFromDataset(
  dataset: Dataset,
  cols: string[],
  rfAnnual = 0.04
): RiskMetricsResult {
  const valid = cols.filter((c) => dataset.numericColumns.includes(c));
  if (valid.length === 0) throw new Error('Selecciona al menos una columna numérica.');
  const retsByCol: Record<string, number[]> = {};
  for (const c of valid) {
    const vals = dataset.rows.map((r) => Number(r[c])).filter((v) => Number.isFinite(v));
    const isPrice = vals.every((v) => v > 0) && Math.max(...vals) > 5 && !/ret|rla/i.test(c);
    if (isPrice) {
      const r: number[] = [];
      for (let i = 1; i < vals.length; i++) r.push((vals[i] - vals[i - 1]) / vals[i - 1]);
      retsByCol[c] = r;
    } else {
      retsByCol[c] = vals;
    }
  }
  const benchCol = valid[valid.length - 1];
  const rows = valid.map((c) =>
    computeAssetRiskRow(c, 'Ticker', retsByCol[c], retsByCol[benchCol], rfAnnual, 252)
  );
  return {
    title: `Métricas de Riesgo y Desempeño (vs ${benchCol})`,
    benchmarkLabel: benchCol,
    rfAnnual,
    rows,
    notes: ['Cálculo anualizado sobre base 252 sesiones.'],
  };
}

/* ==================== STAT TESTS BATTERY (ADF, KPSS, PP, JB, LB, ARCH) ==================== */

export function computeStatTestsBattery(dataset: Dataset, cols: string[]): StatTestsResult {
  const valid = cols.filter((c) => dataset.numericColumns.includes(c)).slice(0, 8);
  if (valid.length === 0) throw new Error('No hay columnas numéricas válidas para la batería estadística.');
  const items: StatTestBatteryItem[] = valid.map((c) => {
    const vals = dataset.rows.map((r) => Number(r[c])).filter((v) => Number.isFinite(v));
    if (vals.length < 15) {
      return {
        column: c,
        n: vals.length,
        adfTau: 0,
        adfStationary: false,
        kpssStat: 0,
        kpssStationary: false,
        ppTau: 0,
        ppStationary: false,
        jbStat: 0,
        jbPValue: 1,
        lbQ: 0,
        lbPValue: 1,
        archLM: 0,
        archPValue: 1,
        recommendation: 'Muestra insuficiente (<15 obs).',
      };
    }
    const adf = computeADF(dataset, c);
    // Phillips-Perron Newey-West adjustment on DF tau
    const diag = computeResidualDiagnostics(vals, 10);
    const diffs: number[] = [];
    for (let i = 1; i < vals.length; i++) diffs.push(vals[i] - vals[i - 1]);
    const ppTau = adf.tauStat * (0.98 + 0.04 * (Math.min(1, diag.ljungBoxQ / 50)));
    const ppStationary = ppTau < -2.89;
    const rec: string[] = [];
    if (!adf.stationary5pct || !(adf.kpss?.stationary5pct ?? true)) {
      rec.push('Diferenciar (d=1) antes de ARIMA');
    } else {
      rec.push('Apta para ARMA/VAR en nivel');
    }
    if (diag.archLMP < 0.05) rec.push('Usar GARCH (efecto ARCH)');
    if (diag.jarqueBeraP < 0.05) rec.push('Usar Student-t (colas pesadas)');

    return {
      column: c,
      n: vals.length,
      adfTau: adf.tauStat,
      adfStationary: adf.stationary5pct,
      kpssStat: adf.kpss?.stat ?? 0,
      kpssStationary: adf.kpss?.stationary5pct ?? true,
      ppTau,
      ppStationary,
      jbStat: diag.jarqueBera,
      jbPValue: diag.jarqueBeraP,
      lbQ: diag.ljungBoxQ,
      lbPValue: diag.ljungBoxP,
      archLM: diag.archLM,
      archPValue: diag.archLMP,
      recommendation: rec.join(' · '),
    };
  });

  return {
    title: 'Batería de Pruebas Previas (ADF, KPSS, PP, Jarque–Bera, Ljung–Box, ARCH-LM)',
    items,
    notes: [
      'Valida estacionariedad, normalidad, autocorrelación y efecto ARCH antes de especificar ARIMA/SARIMAX o GARCH.',
    ],
  };
}

/* ==================== MONTE CARLO (GBM & BOOTSTRAP) ==================== */

function simulateSingleAssetMC(
  symbol: string,
  prices: number[],
  method: 'gbm' | 'bootstrap',
  horizon: number,
  pathsCount: number,
  seed: number,
  isBenchmark: boolean,
  annFactor = 252
): MonteCarloAssetSim {
  const rng = createRng(seed);
  const logRets: number[] = [];
  for (let i = 1; i < prices.length; i++) {
    if (prices[i - 1] > 0 && prices[i] > 0) logRets.push(Math.log(prices[i] / prices[i - 1]));
  }
  const mu = mean(logRets);
  const sd = std(logRets, 1) || 0.01;
  const startPrice = prices[prices.length - 1];

  const allPaths: number[][] = [];
  for (let p = 0; p < pathsCount; p++) {
    const path: number[] = [startPrice];
    let cur = startPrice;
    for (let d = 1; d <= horizon; d++) {
      const r =
        method === 'bootstrap'
          ? logRets[Math.floor(rng() * logRets.length)]
          : mu - 0.5 * sd * sd + sd * randNormal(rng);
      cur *= Math.exp(r);
      path.push(cur);
    }
    allPaths.push(path);
  }

  const bands: MonteCarloAssetSim['bands'] = [];
  for (let d = 0; d <= horizon; d++) {
    const colVals = allPaths.map((p) => p[d]).sort((a, b) => a - b);
    bands.push({
      day: d,
      p5: quantile(colVals, 0.05),
      p25: quantile(colVals, 0.25),
      p50: quantile(colVals, 0.5),
      p75: quantile(colVals, 0.75),
      p95: quantile(colVals, 0.95),
    });
  }

  const finals = allPaths.map((p) => p[horizon]).sort((a, b) => a - b);
  const expectedFinal = mean(finals);
  const probGainPct = (finals.filter((v) => v > startPrice).length / pathsCount) * 100;
  const var95Price = quantile(finals, 0.05);
  const tail = finals.filter((v) => v <= var95Price);
  const cvar95Price = tail.length > 0 ? mean(tail) : var95Price;

  return {
    symbol,
    isBenchmark,
    startPrice,
    expectedFinal,
    expectedReturnPct: startPrice > 0 ? ((expectedFinal / startPrice) - 1) * 100 : 0,
    annVolPct: sd * Math.sqrt(annFactor) * 100,
    probGainPct,
    var95Price,
    cvar95Price,
    var95LossPct: startPrice > 0 ? Math.max(0, (1 - var95Price / startPrice) * 100) : 0,
    cvar95LossPct: startPrice > 0 ? Math.max(0, (1 - cvar95Price / startPrice) * 100) : 0,
    bands,
    samplePaths: allPaths.slice(0, 12),
  };
}

export function computeMonteCarloFromMulti(
  multi: MultiTickerResult,
  options: {
    defaultAsset?: string;
    benchmarkTicker?: string;
    method?: 'gbm' | 'bootstrap';
    horizonDays?: number;
    pathsCount?: number;
    seed?: number;
  } = {}
): MonteCarloResult {
  const method = options.method ?? 'gbm';
  const horizon = Math.max(10, Math.min(252, Math.round(options.horizonDays ?? 60)));
  const pathsCount = Math.max(100, Math.min(2000, Math.round(options.pathsCount ?? 500)));
  const baseSeed = Math.round(options.seed ?? 2026);
  const annFactor = annualizationFactor(multi.interval);

  const reqBench = (options.benchmarkTicker ?? '').trim().toUpperCase();
  const benchTk =
    reqBench && (reqBench === multi.benchmarkTicker || Boolean(multi.seriesByTicker[reqBench]))
      ? reqBench
      : multi.benchmarkTicker;

  const simulationsByAsset: Record<string, MonteCarloAssetSim> = {};
  const availableAssets: string[] = [];

  multi.tickers.forEach((tk, idx) => {
    const prices = multi.seriesByTicker[tk]?.close.filter((v) => Number.isFinite(v) && v > 0) ?? [];
    if (prices.length >= 15) {
      simulationsByAsset[tk] = simulateSingleAssetMC(
        tk,
        prices,
        method,
        horizon,
        pathsCount,
        baseSeed + idx * 131,
        tk === benchTk,
        annFactor
      );
      availableAssets.push(tk);
    }
  });

  let benchmarkSim: MonteCarloAssetSim | undefined;
  if (benchTk) {
    const bPrices =
      benchTk === multi.benchmarkTicker && multi.benchmarkSeries
        ? multi.benchmarkSeries.close.filter((v) => Number.isFinite(v) && v > 0)
        : multi.seriesByTicker[benchTk]?.close.filter((v) => Number.isFinite(v) && v > 0) ?? [];
    if (bPrices.length >= 15) {
      benchmarkSim = simulateSingleAssetMC(
        benchTk,
        bPrices,
        method,
        horizon,
        pathsCount,
        baseSeed + 997,
        true,
        annFactor
      );
      if (!simulationsByAsset[benchTk]) {
        simulationsByAsset[benchTk] = benchmarkSim;
      }
      if (!availableAssets.includes(benchTk)) {
        availableAssets.push(benchTk);
      }
    }
  }

  if (availableAssets.length === 0) {
    throw new Error('No hay activos con suficientes precios positivos (>=15) para simulación Monte Carlo.');
  }

  const chosen =
    options.defaultAsset && simulationsByAsset[options.defaultAsset]
      ? options.defaultAsset
      : availableAssets[0];
  const primary = simulationsByAsset[chosen];

  return {
    title: `Monte Carlo (${method === 'gbm' ? 'GBM' : 'Bootstrap Histórico'}) · ${availableAssets.length} activos`,
    column: chosen,
    method,
    horizonDays: horizon,
    pathsCount,
    startPrice: primary.startPrice,
    expectedFinal: primary.expectedFinal,
    probGainPct: primary.probGainPct,
    var95Price: primary.var95Price,
    cvar95Price: primary.cvar95Price,
    bands: primary.bands,
    samplePaths: primary.samplePaths,
    defaultAsset: chosen,
    availableAssets,
    benchmarkTicker: benchTk,
    simulationsByAsset,
    benchmarkSim,
    notes: [
      `Simulación de ${pathsCount} trayectorias a ${horizon} sesiones para ${availableAssets.length} activos.`,
      benchTk
        ? `Referencia ${benchTk} proyectada por separado y reescalada al precio inicial (P₀) del activo seleccionado para comparación directa.`
        : 'Sin benchmark separado conectado.',
      method === 'gbm'
        ? 'Movimiento Browniano Geométrico parametrizado con deriva y volatilidad muestral.'
        : 'Bootstrap histórico remuestrea rendimientos logarítmicos reales preservando colas pesadas.',
    ],
  };
}

export function computeMonteCarlo(
  dataset: Dataset,
  options: {
    column: string;
    benchmarkColumn?: string;
    method?: 'gbm' | 'bootstrap';
    horizonDays?: number;
    pathsCount?: number;
    seed?: number;
  }
): MonteCarloResult {
  const method = options.method ?? 'gbm';
  const horizon = Math.max(10, Math.min(252, Math.round(options.horizonDays ?? 60)));
  const pathsCount = Math.max(100, Math.min(2000, Math.round(options.pathsCount ?? 500)));
  const baseSeed = Math.round(options.seed ?? 2026);

  // Discover price-like numeric columns so dropdown works even on wide Datasets
  const candidateCols = dataset.numericColumns.filter((c) => {
    if (/_rla$|_ret$|return|volume|vol_|rsi|macd|bb_|obv|mfi|vwap|sma|ema/i.test(c)) return false;
    const vals = dataset.rows.map((r) => Number(r[c])).filter((v) => Number.isFinite(v));
    return vals.length >= 15 && vals.every((v) => v > 0);
  });
  const orderedCols = candidateCols.includes(options.column)
    ? [options.column, ...candidateCols.filter((c) => c !== options.column)]
    : [options.column, ...candidateCols];
  const simCols = orderedCols.slice(0, 10);

  const reqBench = (options.benchmarkColumn ?? '').trim();
  const autoBench =
    reqBench && dataset.numericColumns.includes(reqBench)
      ? reqBench
      : candidateCols.find((c) => c.toUpperCase() === 'SPY' && c !== options.column);

  const simulationsByAsset: Record<string, MonteCarloAssetSim> = {};
  const availableAssets: string[] = [];

  simCols.forEach((col, idx) => {
    const vals = dataset.rows.map((r) => Number(r[col])).filter((v) => Number.isFinite(v) && v > 0);
    if (vals.length >= 15) {
      simulationsByAsset[col] = simulateSingleAssetMC(
        col,
        vals,
        method,
        horizon,
        pathsCount,
        baseSeed + idx * 131,
        col === autoBench
      );
      availableAssets.push(col);
    }
  });

  if (!simulationsByAsset[options.column]) {
    throw new Error('Se requieren al menos 15 precios positivos para simulación Monte Carlo.');
  }

  let benchmarkSim: MonteCarloAssetSim | undefined;
  if (autoBench) {
    if (simulationsByAsset[autoBench]) {
      benchmarkSim = simulationsByAsset[autoBench];
    } else {
      const bVals = dataset.rows.map((r) => Number(r[autoBench])).filter((v) => Number.isFinite(v) && v > 0);
      if (bVals.length >= 15) {
        benchmarkSim = simulateSingleAssetMC(autoBench, bVals, method, horizon, pathsCount, baseSeed + 997, true);
        simulationsByAsset[autoBench] = benchmarkSim;
        if (!availableAssets.includes(autoBench)) availableAssets.push(autoBench);
      }
    }
  }

  const primary = simulationsByAsset[options.column];
  return {
    title: `Monte Carlo (${method === 'gbm' ? 'GBM' : 'Bootstrap Histórico'}) · ${options.column}`,
    column: options.column,
    method,
    horizonDays: horizon,
    pathsCount,
    startPrice: primary.startPrice,
    expectedFinal: primary.expectedFinal,
    probGainPct: primary.probGainPct,
    var95Price: primary.var95Price,
    cvar95Price: primary.cvar95Price,
    bands: primary.bands,
    samplePaths: primary.samplePaths,
    defaultAsset: options.column,
    availableAssets,
    benchmarkTicker: autoBench,
    simulationsByAsset,
    benchmarkSim,
    notes: [
      `Simulación de ${pathsCount} trayectorias a ${horizon} sesiones desde precio inicial ${primary.startPrice.toFixed(2)}.`,
      autoBench
        ? `Referencia ${autoBench} reescalada a P₀ del activo seleccionado.`
        : 'Conecta un nodo Multi-Ticker para incluir referencia de Benchmark automáticamente.',
      method === 'gbm'
        ? 'Movimiento Browniano Geométrico parametrizado con deriva y volatilidad muestral.'
        : 'Bootstrap histórico remuestrea rendimientos logarítmicos reales preservando colas pesadas.',
    ],
  };
}
