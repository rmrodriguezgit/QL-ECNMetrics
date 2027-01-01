/**
 * Bias-Variance Lab Engine (QL-EconometricsIA)
 * Módulo: "Sesgo, Varianza, Capacidad y Regularización" (EUR/USD 15Y)
 *
 * Safeguards:
 * 1. Cero bugs de broadcasting: toda operación métrica aplana vectores a 1D (number[]) y valida longitudes iguales.
 * 2. Cero fuga de datos (data leakage): el centrado (y - mean_tr) y el escalado se ajustan exclusivamente sobre TR.
 * 3. Estabilidad numérica: polinomios de grado alto usan eliminación gaussiana con pivoteo parcial y regularización
 *    de Tikhonov mínima (o L2 sin penalizar intercepto en Ridge).
 */

import type { Dataset } from './types';

export type ResampleRule = 'D' | 'W' | 'ME' | 'QE';
export type ResampleAgg = 'last' | 'mean' | 'first';
export type SplitMode = 'random_sorted' | 'chronological' | 'even_odd';
export type DiagnosisBadge =
  | 'Subajuste (Alto Sesgo)'
  | 'Sobreajuste (Alta Varianza)'
  | 'Balance Óptimo'
  | 'Solo muestra (sin VA/TE)';

export interface BVSeriesArtifact {
  ticker: string;
  period: string;
  interval: string;
  resampleRule: ResampleRule;
  agg: ResampleAgg;
  dates: string[];
  values: number[]; // Strictly 1D
  rawCount: number;
  live: boolean;
  source: string;
  dataset: Dataset;
  shape: string;
}

export interface BVArrayArtifact {
  xGrid: number[]; // Strictly 1D
  y: number[]; // Strictly 1D (centered if centerTarget=true)
  yRaw: number[]; // Strictly 1D
  dates: string[];
  meanOffset: number;
  centered: boolean;
  centeredOnTrOnly: boolean;
  rangeMin: number;
  rangeMax: number;
  shape: string;
  dataset: Dataset;
}

export interface BVSplitArtifact {
  mode: SplitMode;
  seed: number;
  takeFirst: number;
  trRatio: number;
  vaRatio: number;
  teRatio: number;
  xAll: number[];
  yAll: number[];
  datesAll: string[];
  xTr: number[];
  yTr: number[];
  xVa: number[];
  yVa: number[];
  xTe: number[];
  yTe: number[];
  trIndices: number[];
  vaIndices: number[];
  teIndices: number[];
  meanOffset: number;
  zeroLeakageApplied: boolean;
  shape: string;
  dataset: Dataset;
}

export interface BVMetrics1D {
  n: number;
  mse: number; // (1/n) * SSE (predicción / ML)
  rmse: number;
  r2: number;
  mae: number; // Error absoluto medio (L1; NO es sesgo)
  biasSigned: number; // Sesgo medio residual: mean(y - ŷ); = 0 en OLS TR con intercepto
  varPred: number; // Dispersión de la curva ajustada Var_x(ŷ) (NO es Var_D del estimador)
  s2?: number | null; // Estimador insesgado de σ²: SSE / (n - p) cuando n > p
  r2Adj?: number | null; // R² ajustado por grados de libertad (n - p)
}

export interface BVPolyCoefRow {
  term: string;
  degree: number;
  coef: number;
}

export interface BVHistoryPoint {
  epoch: number;
  loss: number;
  valLoss: number | null;
}

export interface BVWindowSweepPoint {
  windowN: number;
  trainMse: number;
  fullMse: number;
  extrapMse: number;
  r2All: number;
  coefNormL2: number;
}

export interface BVModelArtifact {
  id: string;
  label: string;
  kind: 'ols_poly' | 'ridge_poly' | 'dnn_seq';
  color: string;
  degree?: number;
  alpha?: number;
  windowN?: number;
  hiddenLayers?: number;
  hiddenUnits?: number;
  activation?: string;
  optimizer?: string;
  epochsRequested?: number;
  epochsRun?: number;
  bestEpoch?: number;
  earlyStopped?: boolean;
  monitor?: string;
  patience?: number;
  totalParams: number;
  effectiveParams?: number;
  effectiveUnits?: number;
  basisLabel?: 'x' | 'z';
  coefNormL2: number;
  coefs?: number[];
  summaryTable?: BVPolyCoefRow[];
  history?: BVHistoryPoint[];
  windowSweep?: BVWindowSweepPoint[];
  xEval: number[];
  yEvalPred: number[];
  yPredTr: number[];
  yPredVa: number[];
  yPredTe: number[];
  metricsTr: BVMetrics1D;
  metricsVa: BVMetrics1D | null;
  metricsTe: BVMetrics1D | null;
  metricsAll: BVMetrics1D;
  diagnosis: DiagnosisBadge;
  diagnosisReason: string;
  zeroLeakageApplied: boolean;
  meanOffset: number;
  shape: string;
  notes: string[];
}

export interface BVEvalRow {
  id: string;
  label: string;
  kind: string;
  complexityLabel: string;
  totalParams: number;
  effectiveParams?: number;
  basisLabel?: 'x' | 'z';
  coefNormL2: number;
  mseTr: number;
  rmseTr: number;
  r2Tr: number;
  r2AdjTr: number | null;
  s2Tr: number | null;
  maeTr: number;
  biasSignedTr: number;
  varPredTr: number;
  mseVa: number | null;
  rmseVa: number | null;
  r2Va: number | null;
  maeVa: number | null;
  mseTe: number | null;
  rmseTe: number | null;
  r2Te: number | null;
  mseAll: number;
  diagnosis: DiagnosisBadge;
  reason: string;
  color: string;
}

export interface BVEvalResult {
  title: string;
  rows: BVEvalRow[];
  bestByValId: string | null;
  zeroLeakageVerified: boolean;
  broadcastGuardPassed: boolean;
  summary: string;
  decompositionFormula: string;
}

export interface BVVizResult {
  title: string;
  xAll: number[];
  yAll: number[];
  xTr: number[];
  yTr: number[];
  xVa: number[];
  yVa: number[];
  xTe: number[];
  yTe: number[];
  models: BVModelArtifact[];
  hasLossCurves: boolean;
  hasWindowSweep: boolean;
  zeroLeakageApplied: boolean;
  meanOffset: number;
}

// ============================================================================
// 1. Strict 1D Safeguards & Deterministic PRNG
// ============================================================================

export function flatten1D(input: unknown, name = 'vector'): number[] {
  if (input == null) {
    throw new Error(`El vector "${name}" está vacío o no definido.`);
  }
  const out: number[] = [];
  const walk = (v: unknown) => {
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) {
        throw new Error(`Valor no finito detectado en "${name}".`);
      }
      out.push(v);
    } else if (ArrayBuffer.isView(v)) {
      const typed = v as unknown as ArrayLike<number>;
      for (let i = 0; i < typed.length; i++) {
        const val = Number(typed[i]);
        if (!Number.isFinite(val)) {
          throw new Error(`Valor no finito detectado en "${name}" en índice ${i}.`);
        }
        out.push(val);
      }
    } else if (Array.isArray(v)) {
      for (let i = 0; i < v.length; i++) {
        walk(v[i]);
      }
    } else {
      throw new Error(`Tipo inesperado dentro de "${name}": se esperaba número o arreglo 1D.`);
    }
  };
  walk(input);
  return out;
}

export function assertSameLength1D(
  yTrueRaw: unknown,
  yPredRaw: unknown,
  context = 'métricas'
): { yTrue: number[]; yPred: number[] } {
  const yTrue = flatten1D(yTrueRaw, 'y_true');
  const yPred = flatten1D(yPredRaw, 'y_pred');
  if (yTrue.length !== yPred.length) {
    throw new Error(
      `[Guardia 1D] Longitudes incompatibles en ${context}: y_true (${yTrue.length},) vs y_pred (${yPred.length},). Se bloqueó el broadcasting.`
    );
  }
  if (yTrue.length === 0) {
    throw new Error(`[Guardia 1D] Vectores vacíos en ${context}.`);
  }
  return { yTrue, yPred };
}

export function createDeterministicRng(seed: number): () => number {
  let state = (Math.floor(seed) >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export function mean1D(arr: number[]): number {
  if (arr.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  return sum / arr.length;
}

export function std1D(arr: number[], ddof = 0): number {
  if (arr.length <= ddof) return 1;
  const m = mean1D(arr);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    sum += d * d;
  }
  return Math.sqrt(sum / (arr.length - ddof)) || 1e-8;
}

export function computeMetrics1D(yTrueRaw: unknown, yPredRaw: unknown, numParams?: number): BVMetrics1D {
  const { yTrue, yPred } = assertSameLength1D(yTrueRaw, yPredRaw, 'computeMetrics1D');
  const n = yTrue.length;
  let sse = 0;
  let absErr = 0;
  let signedErr = 0;
  const mTrue = mean1D(yTrue);
  const mPred = mean1D(yPred);
  let sst = 0;
  let predVarSum = 0;

  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    sse += err * err;
    absErr += Math.abs(err);
    signedErr += err;
    const dt = yTrue[i] - mTrue;
    sst += dt * dt;
    const dp = yPred[i] - mPred;
    predVarSum += dp * dp;
  }

  const mse = sse / n;
  const rmse = Math.sqrt(mse);
  const r2 = sst > 1e-15 ? 1 - sse / sst : 0;
  const mae = absErr / n;
  const biasSigned = signedErr / n;
  const varPred = predVarSum / n;
  const hasDf = numParams !== undefined && n > numParams && numParams >= 1;
  const s2 = hasDf ? sse / (n - numParams!) : null;
  const r2Adj = hasDf && sst > 1e-15 ? 1 - (1 - r2) * ((n - 1) / (n - numParams!)) : null;

  return { n, mse, rmse, r2, mae, biasSigned, varPred, s2, r2Adj };
}

export const MODEL_COLORS = [
  '#38bdf8', // sky
  '#facc15', // yellow
  '#f472b6', // pink
  '#6cc9ac', // emerald
  '#a78bfa', // violet
  '#fb923c', // orange
];

// ============================================================================
// 2. Linear Algebra & Polynomial Helpers
// ============================================================================

function polyDesignMatrix(x: number[], degree: number): number[][] {
  const n = x.length;
  const d = Math.max(1, Math.min(25, Math.round(degree)));
  const X: number[][] = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array<number>(d + 1);
    row[0] = 1;
    let p = 1;
    for (let j = 1; j <= d; j++) {
      p *= x[i];
      row[j] = p;
    }
    X[i] = row;
  }
  return X;
}

function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M: number[][] = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }
    const diag = M[col][col];
    if (Math.abs(diag) < 1e-14) {
      M[col][col] = diag >= 0 ? 1e-12 : -1e-12;
    }
    const pivot = M[col][col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r][col] / pivot;
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let sum = M[r][n];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r][c] * x[c];
    }
    x[r] = sum / M[r][r];
  }
  return x;
}

/**
 * Fits polynomial regression of degree d with optional L2 (Ridge) penalty.
 * Note: For Ridge (alpha > 0), the intercept β₀ is NOT penalized (matches scikit-learn Ridge).
 * For numerical stability at high degrees, we solve on standardized basis powers and map back cleanly
 * for OLS when alpha === 0, or directly with unpenalized intercept when alpha > 0.
 */
function fitPolynomial(
  xTr: number[],
  yTr: number[],
  degree: number,
  alpha = 0
): {
  coefs: number[];
  predict: (xVals: number[]) => number[];
  coefNormL2: number;
  basisLabel: 'x' | 'z';
  xMean: number;
  xStd: number;
} {
  const d = Math.max(1, Math.min(25, Math.round(degree)));
  const n = xTr.length;
  const cols = d + 1;

  if (alpha > 0) {
    // Ridge on unscaled Vandermonde with unpenalized intercept (exact match with PolynomialFeatures + Ridge)
    const X = polyDesignMatrix(xTr, d);
    const XtX: number[][] = Array.from({ length: cols }, () => new Array<number>(cols).fill(0));
    const Xty = new Array<number>(cols).fill(0);
    for (let i = 0; i < n; i++) {
      const xi = X[i];
      const yi = yTr[i];
      for (let j = 0; j < cols; j++) {
        const xij = xi[j];
        Xty[j] += xij * yi;
        for (let k = j; k < cols; k++) {
          XtX[j][k] += xij * xi[k];
        }
      }
    }
    for (let j = 0; j < cols; j++) {
      for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
      if (j > 0) XtX[j][j] += alpha;
      else XtX[j][j] += 1e-12;
    }
    const coefs = solveLinearSystem(XtX, Xty);
    const coefNormL2 = Math.sqrt(coefs.slice(1).reduce((s, c) => s + c * c, 0));
    const predict = (xVals: number[]) =>
      xVals.map((xv) => {
        let sum = coefs[0];
        let p = 1;
        for (let j = 1; j <= d; j++) {
          p *= xv;
          sum += coefs[j] * p;
        }
        return sum;
      });
    return { coefs, predict, coefNormL2, basisLabel: 'x', xMean: 0, xStd: 1 };
  }

  // OLS: solve on centered & scaled basis z = (x - x̄_TR) / s_x_TR for numerical conditioning (degrees 1..25)
  const xMean = mean1D(xTr);
  const xStd = std1D(xTr) || 1;
  const xs = xTr.map((v) => (v - xMean) / xStd);
  const X = polyDesignMatrix(xs, d);
  const colScales = new Array<number>(cols).fill(1);
  for (let j = 1; j < cols; j++) {
    let normSq = 0;
    for (let i = 0; i < n; i++) normSq += X[i][j] * X[i][j];
    const scale = Math.sqrt(normSq / n) || 1;
    colScales[j] = scale;
    for (let i = 0; i < n; i++) X[i][j] /= scale;
  }

  const XtX: number[][] = Array.from({ length: cols }, () => new Array<number>(cols).fill(0));
  const Xty = new Array<number>(cols).fill(0);
  for (let i = 0; i < n; i++) {
    const xi = X[i];
    const yi = yTr[i];
    for (let j = 0; j < cols; j++) {
      const xij = xi[j];
      Xty[j] += xij * yi;
      for (let k = j; k < cols; k++) {
        XtX[j][k] += xij * xi[k];
      }
    }
  }
  const jitter = d >= 14 ? 1e-10 : 1e-12;
  for (let j = 0; j < cols; j++) {
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
    XtX[j][j] += jitter;
  }
  const betaScaled = solveLinearSystem(XtX, Xty);

  const predict = (xVals: number[]) =>
    xVals.map((xv) => {
      const z = (xv - xMean) / xStd;
      let sum = betaScaled[0];
      let p = 1;
      for (let j = 1; j <= d; j++) {
        p *= z;
        sum += betaScaled[j] * (p / colScales[j]);
      }
      return sum;
    });

  // Coefficients expressed explicitly in the standardized z = (x - xMean) / xStd basis
  const coefs = betaScaled.map((b, j) => (j === 0 ? b : b / colScales[j]));
  const coefNormL2 = Math.sqrt(coefs.slice(1).reduce((s, c) => s + c * c, 0));
  return { coefs, predict, coefNormL2, basisLabel: 'z', xMean, xStd };
}

// ============================================================================
// 3. Node 1: Data_Yahoo_Resample (EUR/USD 15Y monthly default + live resample)
// ============================================================================

export function parsePeriodYears(periodRaw: string): number {
  const s = String(periodRaw || '15y').trim().toLowerCase();
  const m = s.match(/^(\d+)\s*([ymd])$/);
  if (!m) return 15;
  const val = Number(m[1]);
  if (m[2] === 'y') return Math.max(1, Math.min(40, val));
  if (m[2] === 'm') return Math.max(0.25, val / 12);
  return Math.max(0.1, val / 365);
}

export function resampleBars(
  bars: { date: string; close: number }[],
  rule: ResampleRule,
  agg: ResampleAgg
): { dates: string[]; values: number[] } {
  if (bars.length === 0) return { dates: [], values: [] };
  const sorted = [...bars]
    .filter((b) => Number.isFinite(b.close) && b.date)
    .sort((a, b) => a.date.localeCompare(b.date));

  if (rule === 'D') {
    return {
      dates: sorted.map((b) => b.date),
      values: sorted.map((b) => b.close),
    };
  }

  const bucketKey = (iso: string): string => {
    const [y, m, d] = iso.slice(0, 10).split('-').map(Number);
    if (rule === 'ME') {
      return `${y}-${String(m).padStart(2, '0')}`;
    }
    if (rule === 'QE') {
      const q = Math.ceil(m / 3);
      return `${y}-Q${q}`;
    }
    // ISO week bucket
    const dt = new Date(Date.UTC(y, m - 1, d));
    const dayNum = dt.getUTCDay() || 7;
    dt.setUTCDate(dt.getUTCDate() + 4 - dayNum);
    const yearStart = new Date(Date.UTC(dt.getUTCFullYear(), 0, 1));
    const weekNo = Math.ceil(((dt.getTime() - yearStart.getTime()) / 86400000 + 1) / 7);
    return `${dt.getUTCFullYear()}-W${String(weekNo).padStart(2, '0')}`;
  };

  const buckets = new Map<string, { date: string; close: number }[]>();
  for (const bar of sorted) {
    const k = bucketKey(bar.date);
    const list = buckets.get(k);
    if (list) list.push(bar);
    else buckets.set(k, [bar]);
  }

  const dates: string[] = [];
  const values: number[] = [];
  for (const [, list] of buckets.entries()) {
    const lastBar = list[list.length - 1];
    dates.push(lastBar.date.slice(0, 10));
    if (agg === 'first') {
      values.push(list[0].close);
    } else if (agg === 'mean') {
      values.push(mean1D(list.map((x) => x.close)));
    } else {
      values.push(lastBar.close);
    }
  }
  return { dates, values };
}

/**
 * Deterministic 15Y monthly EUR/USD reference series (181 monthly-end observations)
 * mirroring historical macro cycles (2011–2026) for offline/test reproducibility.
 */
export function generateSyntheticEurUsdMonthly(
  count = 181,
  ticker = 'EURUSD=X',
  seed = 100
): { dates: string[]; values: number[] } {
  const rng = createDeterministicRng(seed);
  const dates: string[] = [];
  const values: number[] = [];

  // Build end-of-month dates ending 2026-12-31
  const endYear = 2026;
  const endMonth = 12;
  const startMonthTotal = endYear * 12 + (endMonth - 1) - (count - 1);

  for (let i = 0; i < count; i++) {
    const total = startMonthTotal + i;
    const yr = Math.floor(total / 12);
    const mo = (total % 12) + 1;
    const lastDay = new Date(Date.UTC(yr, mo, 0)).getUTCDate();
    dates.push(`${yr}-${String(mo).padStart(2, '0')}-${String(lastDay).padStart(2, '0')}`);

    // Normalized progress 0..1 across 15 years
    const t = count > 1 ? i / (count - 1) : 0;
    const isEurUsd = ticker.toUpperCase().includes('EURUSD');
    if (isEurUsd) {
      // Smooth realistic EUR/USD curve: ~1.31 -> 1.38 -> 1.07 -> 1.22 -> 1.00 -> 1.11 -> 1.06
      const macro =
        1.165 +
        0.135 * Math.cos(t * 2.1 * Math.PI - 0.5) +
        0.065 * Math.sin(t * 5.2 * Math.PI + 0.6) -
        0.08 * t +
        0.025 * Math.sin(t * 11.4 * Math.PI);
      const shock = 0.017 * randNormal(rng);
      const price = Math.max(0.95, Math.min(1.48, macro + shock));
      values.push(Number(price.toFixed(5)));
    } else {
      // Generic asset curve for user-supplied tickers offline
      const drift = 100 * Math.exp(0.06 * t * 10 + 0.22 * Math.sin(t * 4.5 * Math.PI) + 0.03 * randNormal(rng));
      values.push(Number(drift.toFixed(4)));
    }
  }
  return { dates, values };
}

export function buildBVSeriesArtifact(args: {
  ticker: string;
  period: string;
  interval: string;
  resampleRule: ResampleRule;
  agg: ResampleAgg;
  dates: string[];
  values: number[];
  rawCount: number;
  live: boolean;
  source: string;
}): BVSeriesArtifact {
  const values1d = flatten1D(args.values, 'values_1d');
  const dates = args.dates.slice(0, values1d.length);
  const rows = dates.map((d, i) => ({
    periodo: i + 1,
    fecha: d,
    close: values1d[i],
  }));
  const dataset: Dataset = {
    name: `${args.ticker} (${args.resampleRule}, ${args.period})`,
    source: args.source,
    columns: ['periodo', 'fecha', 'close'],
    numericColumns: ['periodo', 'close'],
    rows,
    meta: { ticker: args.ticker, rule: args.resampleRule, agg: args.agg, live: args.live ? 1 : 0 },
  };
  return {
    ...args,
    dates,
    values: values1d,
    dataset,
    shape: `(${values1d.length},)`,
  };
}

// ============================================================================
// 4. Node 2: Feature_Synthetic_Grid_&_Center (strict zero-leakage option)
// ============================================================================

export function computeGridAndCenter(
  seriesValuesRaw: number[],
  dates: string[],
  options: {
    rangeMin?: number;
    rangeMax?: number;
    centerTarget?: boolean;
    trIndices?: number[]; // Optional TR subset indices to prevent data leakage
    label?: string;
  } = {}
): BVArrayArtifact {
  const yRaw = flatten1D(seriesValuesRaw, 'values_1d');
  const n = yRaw.length;
  if (n < 4) {
    throw new Error('Se requieren al menos 4 observaciones para generar la rejilla sintética.');
  }
  const rangeMin = Number.isFinite(options.rangeMin) ? Number(options.rangeMin) : -2.0;
  const rangeMax = Number.isFinite(options.rangeMax) ? Number(options.rangeMax) : 2.0;
  if (rangeMax <= rangeMin) {
    throw new Error('range_max debe ser estrictamente mayor que range_min.');
  }
  const centerTarget = options.centerTarget !== false;

  // np.linspace(range_min, range_max, n)
  const xGrid = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    xGrid[i] = rangeMin + ((rangeMax - rangeMin) * i) / (n - 1);
  }

  let meanOffset = 0;
  let centeredOnTrOnly = false;
  if (centerTarget) {
    if (options.trIndices && options.trIndices.length > 0) {
      const trVals = options.trIndices
        .filter((idx) => idx >= 0 && idx < n)
        .map((idx) => yRaw[idx]);
      meanOffset = mean1D(trVals);
      centeredOnTrOnly = true;
    } else {
      meanOffset = mean1D(yRaw);
    }
  }
  const y = centerTarget ? vSubtract(yRaw, meanOffset) : [...yRaw];
  const safeDates = dates.length === n ? dates : xGrid.map((_, i) => String(i + 1));

  const dataset: Dataset = {
    name: options.label || 'Rejilla sintética y serie centrada',
    source: centeredOnTrOnly
      ? `Centrado en TR (offset = ${meanOffset.toFixed(5)})`
      : centerTarget
        ? `Centrado global (offset = ${meanOffset.toFixed(5)})`
        : 'Sin centrado previo (listo para Split TR/VA/TE sin fuga)',
    columns: ['idx', 'fecha', 'X_grid', 'y_raw', 'y_centered'],
    numericColumns: ['idx', 'X_grid', 'y_raw', 'y_centered'],
    rows: xGrid.map((xg, i) => ({
      idx: i,
      fecha: safeDates[i],
      X_grid: Number(xg.toFixed(5)),
      y_raw: Number(yRaw[i].toFixed(5)),
      y_centered: Number(y[i].toFixed(5)),
    })),
  };

  return {
    xGrid,
    y,
    yRaw,
    dates: safeDates,
    meanOffset,
    centered: centerTarget,
    centeredOnTrOnly,
    rangeMin,
    rangeMax,
    shape: `(${n},)`,
    dataset,
  };
}

function vSubtract(arr: number[], offset: number): number[] {
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) out[i] = arr[i] - offset;
  return out;
}

// ============================================================================
// 5. Node 3: Split_TR_VA_TE (with strict TR-only zero-leakage centering!)
// ============================================================================

export function computeSplitTrVaTe(
  grid: BVArrayArtifact,
  options: {
    mode?: SplitMode;
    trRatio?: number;
    vaRatio?: number;
    teRatio?: number;
    centerTr?: boolean;
    takeFirst?: number;
    seed?: number;
  } = {}
): BVSplitArtifact {
  const mode: SplitMode = options.mode ?? 'random_sorted';
  const seed = Number.isFinite(options.seed) ? Number(options.seed) : 100;
  const takeFirstRaw = Math.round(Number(options.takeFirst ?? 0));
  const fullN = grid.xGrid.length;
  const n = takeFirstRaw > 0 ? Math.min(fullN, Math.max(6, takeFirstRaw)) : fullN;

  const xSub = grid.xGrid.slice(0, n);
  const yBase = (options.centerTr !== false ? grid.yRaw : grid.y).slice(0, n);
  const dSub = grid.dates.slice(0, n);

  const trRatio = Math.max(0.1, Math.min(0.9, Number(options.trRatio ?? 0.5)));
  const vaRatio = Math.max(0.05, Math.min(0.8, Number(options.vaRatio ?? 0.25)));
  const teRatio = Math.max(0, Math.min(0.8, Number(options.teRatio ?? Math.max(0, 1 - trRatio - vaRatio))));

  let trIndices: number[] = [];
  let vaIndices: number[] = [];
  let teIndices: number[] = [];

  if (mode === 'even_odd') {
    for (let i = 0; i < n; i++) {
      if (i % 2 === 0) trIndices.push(i);
      else vaIndices.push(i);
    }
    teIndices = [];
  } else if (mode === 'chronological') {
    const nTr = Math.max(2, Math.floor(n * trRatio));
    const nVa = teRatio > 0 ? Math.max(1, Math.floor(n * vaRatio)) : n - nTr;
    for (let i = 0; i < n; i++) {
      if (i < nTr) trIndices.push(i);
      else if (i < nTr + nVa) vaIndices.push(i);
      else teIndices.push(i);
    }
  } else {
    // random_sorted: deterministic Fisher-Yates shuffle, then sort each subset by index
    const rng = createDeterministicRng(seed);
    const perm = Array.from({ length: n }, (_, i) => i);
    for (let i = perm.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = perm[i];
      perm[i] = perm[j];
      perm[j] = tmp;
    }
    const nTr = Math.max(2, Math.floor(n * trRatio));
    const nVa = teRatio > 0 ? Math.max(1, Math.floor(n * vaRatio)) : n - nTr;
    trIndices = perm.slice(0, nTr).sort((a, b) => a - b);
    vaIndices = perm.slice(nTr, nTr + nVa).sort((a, b) => a - b);
    teIndices = perm.slice(nTr + nVa).sort((a, b) => a - b);
  }

  // ZERO DATA LEAKAGE: compute mean_tr exclusively on TR subset!
  const centerTr = options.centerTr !== false;
  const meanOffset = centerTr ? mean1D(trIndices.map((i) => yBase[i])) : grid.meanOffset;
  const yAll = centerTr ? vSubtract(yBase, meanOffset) : [...yBase];

  const xTr = trIndices.map((i) => xSub[i]);
  const yTr = trIndices.map((i) => yAll[i]);
  const xVa = vaIndices.map((i) => xSub[i]);
  const yVa = vaIndices.map((i) => yAll[i]);
  const xTe = teIndices.map((i) => xSub[i]);
  const yTe = teIndices.map((i) => yAll[i]);

  const role = new Array<string>(n).fill('TE');
  trIndices.forEach((i) => { role[i] = 'TR'; });
  vaIndices.forEach((i) => { role[i] = 'VA'; });

  const dataset: Dataset = {
    name: `Split ${mode} (${xTr.length}/${xVa.length}/${xTe.length})`,
    source: centerTr
      ? `Sin fuga: mean_tr = ${meanOffset.toFixed(5)} aplicado a TR, VA y TE`
      : `Modo ${mode} · semilla ${seed}`,
    columns: ['idx', 'fecha', 'X_grid', 'y', 'split'],
    numericColumns: ['idx', 'X_grid', 'y'],
    rows: xSub.map((xv, i) => ({
      idx: i,
      fecha: dSub[i],
      X_grid: Number(xv.toFixed(5)),
      y: Number(yAll[i].toFixed(5)),
      split: role[i],
    })),
  };

  return {
    mode,
    seed,
    takeFirst: takeFirstRaw,
    trRatio,
    vaRatio,
    teRatio,
    xAll: xSub,
    yAll,
    datesAll: dSub,
    xTr,
    yTr,
    xVa,
    yVa,
    xTe,
    yTe,
    trIndices,
    vaIndices,
    teIndices,
    meanOffset,
    zeroLeakageApplied: centerTr || grid.centeredOnTrOnly,
    shape: `TR(${xTr.length},) VA(${xVa.length},) TE(${xTe.length},)`,
    dataset,
  };
}

// ============================================================================
// 6. Auto-diagnosis Badge Helper
// ============================================================================

function classifyBiasVariance(
  metricsTr: BVMetrics1D,
  metricsVa: BVMetrics1D | null,
  metricsTe: BVMetrics1D | null
): { diagnosis: DiagnosisBadge; reason: string } {
  const evalM = metricsVa ?? metricsTe;
  if (!evalM) {
    return {
      diagnosis: 'Solo muestra (sin VA/TE)',
      reason: `Sin partición de validación/prueba no es posible estimar varianza fuera de muestra ni diagnosticar sobreajuste (R² TR = ${metricsTr.r2.toFixed(3)}, R² adj = ${metricsTr.r2Adj != null ? metricsTr.r2Adj.toFixed(3) : '—'}).`,
    };
  }

  const ratio = metricsTr.mse > 1e-12 ? evalM.mse / metricsTr.mse : 1;
  if (metricsTr.r2 < 0.40 && evalM.r2 < 0.40) {
    return {
      diagnosis: 'Subajuste (Alto Sesgo)',
      reason: `Alto error tanto en TR (R²=${metricsTr.r2.toFixed(3)}) como en VA/TE (R²=${evalM.r2.toFixed(3)}).`,
    };
  }
  if (ratio > 2.2 || evalM.r2 < metricsTr.r2 - 0.25 || evalM.mse > metricsTr.mse * 2.5) {
    return {
      diagnosis: 'Sobreajuste (Alta Varianza)',
      reason: `Brecha severa: MSE VA/TE es ${ratio.toFixed(1)}× mayor que MSE TR (R² TR=${metricsTr.r2.toFixed(3)} vs VA=${evalM.r2.toFixed(3)}).`,
    };
  }
  return {
    diagnosis: 'Balance Óptimo',
    reason: `Buena generalización: MSE TR=${metricsTr.mse.toFixed(5)} vs VA/TE=${evalM.mse.toFixed(5)} (razón ${ratio.toFixed(2)}×).`,
  };
}

// ============================================================================
// 7. Node 4: Model_OLS_Polynomial
// ============================================================================

export function computeOlsPolynomial(
  source: { split?: BVSplitArtifact; array?: BVArrayArtifact },
  options: {
    id: string;
    label?: string;
    color?: string;
    degree?: number;
    windowN?: number;
    sweepMode?: 'none' | 'capacity' | 'window';
    windowSteps?: string;
  }
): BVModelArtifact {
  const degree = Math.max(1, Math.min(25, Math.round(Number(options.degree ?? 5))));
  const split = source.split;
  const arr = source.array;
  if (!split && !arr) {
    throw new Error('Conecta un nodo "Feature_Synthetic_Grid_&_Center" o "Split_TR_VA_TE" como entrada.');
  }

  const xFull = split ? split.xAll : arr!.xGrid;
  const yFull = split ? split.yAll : arr!.y;
  const xTrBase = split ? split.xTr : xFull;
  const yTrBase = split ? split.yTr : yFull;
  const xVa = split ? split.xVa : [];
  const yVa = split ? split.yVa : [];
  const xTe = split ? split.xTe : [];
  const yTe = split ? split.yTe : [];

  const reqWin = Math.round(Number(options.windowN ?? 0));
  const useWin = reqWin > 0 && reqWin < xTrBase.length;
  const xTr = useWin ? xTrBase.slice(0, Math.max(degree + 2, reqWin)) : xTrBase;
  const yTr = useWin ? yTrBase.slice(0, Math.max(degree + 2, reqWin)) : yTrBase;

  const fitted = fitPolynomial(xTr, yTr, degree, 0);
  const yPredTr = fitted.predict(xTr);
  const yPredVa = xVa.length > 0 ? fitted.predict(xVa) : [];
  const yPredTe = xTe.length > 0 ? fitted.predict(xTe) : [];
  const yEvalPred = fitted.predict(xFull);

  const pCount = degree + 1;
  const metricsTr = computeMetrics1D(yTr, yPredTr, pCount);
  const metricsVa = xVa.length > 0 ? computeMetrics1D(yVa, yPredVa) : null;
  const metricsTe = xTe.length > 0 ? computeMetrics1D(yTe, yPredTe) : null;
  const metricsAll = computeMetrics1D(yFull, yEvalPred);

  // Extrapolation window sweep (Example 3: i = 10, 30, 50, ..., 170 evaluated on full 181 points)
  let windowSweep: BVWindowSweepPoint[] | undefined;
  if (options.sweepMode === 'window') {
    const rawSteps = String(options.windowSteps ?? '10,30,50,70,90,110,130,150,170')
      .split(',')
      .map((s) => Math.round(Number(s.trim())))
      .filter((v) => Number.isFinite(v) && v >= degree + 1 && v < xFull.length);
    const steps = rawSteps.length > 0 ? rawSteps : [10, 30, 50, 70, 90, 110, 130, 150, 170].filter((v) => v < xFull.length);
    windowSweep = steps.map((w) => {
      const xw = xFull.slice(0, w);
      const yw = yFull.slice(0, w);
      const fitW = fitPolynomial(xw, yw, degree, 0);
      const predW = fitW.predict(xw);
      const predFull = fitW.predict(xFull);
      const predExtrap = predFull.slice(w);
      const yExtrap = yFull.slice(w);
      const mTr = computeMetrics1D(yw, predW);
      const mAll = computeMetrics1D(yFull, predFull);
      const mExt = yExtrap.length > 0 ? computeMetrics1D(yExtrap, predExtrap) : mAll;
      return {
        windowN: w,
        trainMse: mTr.mse,
        fullMse: mAll.mse,
        extrapMse: mExt.mse,
        r2All: mAll.r2,
        coefNormL2: fitW.coefNormL2,
      };
    });
  }

  const basisSym = fitted.basisLabel;
  const summaryTable: BVPolyCoefRow[] = fitted.coefs.map((coef, dIdx) => ({
    term: dIdx === 0 ? 'β₀ (intercepto)' : dIdx === 1 ? `β₁ · ${basisSym}` : `β${dIdx} · ${basisSym}^${dIdx}`,
    degree: dIdx,
    coef,
  }));

  const { diagnosis, reason } = classifyBiasVariance(metricsTr, metricsVa, metricsTe);
  const notes: string[] = [
    `Grado polinómico d = ${degree} (p = ${pCount} parámetros, gl = ${Math.max(0, xTr.length - pCount)}).`,
    `Base de coeficientes: z = (x − ${fitted.xMean.toFixed(4)}) / ${fitted.xStd.toFixed(4)} (estandarizada en TR para estabilidad numérica).`,
    `Norma L2 en base z: ||β₁..d||₂ = ${fitted.coefNormL2.toFixed(4)} · Sesgo residual medio TR = ${metricsTr.biasSigned.toExponential(1)}.`,
  ];
  if (useWin) {
    notes.push(`Entrenado con ventana inicial i = ${xTr.length} puntos y evaluado sobre los ${xFull.length} puntos (extrapolación).`);
  }
  if (windowSweep && windowSweep.length > 0) {
    const worst = windowSweep.reduce((a, b) => (b.extrapMse > a.extrapMse ? b : a));
    const best = windowSweep.reduce((a, b) => (b.extrapMse < a.extrapMse ? b : a));
    notes.push(`Barrido de extrapolación: peor MSE=${worst.extrapMse.toExponential(2)} en i=${worst.windowN} vs mejor MSE=${best.extrapMse.toFixed(5)} en i=${best.windowN}.`);
  }

  return {
    id: options.id,
    label: options.label || `OLS (deg=${degree})`,
    kind: 'ols_poly',
    color: options.color || MODEL_COLORS[0],
    degree,
    windowN: useWin ? xTr.length : undefined,
    totalParams: pCount,
    effectiveParams: pCount,
    basisLabel: fitted.basisLabel,
    coefNormL2: fitted.coefNormL2,
    coefs: fitted.coefs,
    summaryTable,
    windowSweep,
    xEval: xFull,
    yEvalPred,
    yPredTr,
    yPredVa,
    yPredTe,
    metricsTr,
    metricsVa,
    metricsTe,
    metricsAll,
    diagnosis,
    diagnosisReason: reason,
    zeroLeakageApplied: split ? split.zeroLeakageApplied : arr!.centeredOnTrOnly,
    meanOffset: split ? split.meanOffset : arr!.meanOffset,
    shape: `(${yEvalPred.length},)`,
    notes,
  };
}

// ============================================================================
// 8. Node 5: Model_Ridge_Polynomial (L2 regularization, unpenalized intercept)
// ============================================================================

export function computeRidgePolynomial(
  source: { split?: BVSplitArtifact; array?: BVArrayArtifact },
  options: {
    id: string;
    label?: string;
    color?: string;
    degree?: number;
    alpha?: number;
  }
): BVModelArtifact {
  const degree = Math.max(1, Math.min(25, Math.round(Number(options.degree ?? 9))));
  const alpha = Math.max(0, Number(options.alpha ?? 0.1));
  const split = source.split;
  const arr = source.array;
  if (!split && !arr) {
    throw new Error('Conecta un nodo "Feature_Synthetic_Grid_&_Center" o "Split_TR_VA_TE" como entrada.');
  }

  const xFull = split ? split.xAll : arr!.xGrid;
  const yFull = split ? split.yAll : arr!.y;
  const xTr = split ? split.xTr : xFull;
  const yTr = split ? split.yTr : yFull;
  const xVa = split ? split.xVa : [];
  const yVa = split ? split.yVa : [];
  const xTe = split ? split.xTe : [];
  const yTe = split ? split.yTe : [];

  const fitted = fitPolynomial(xTr, yTr, degree, alpha);
  const yPredTr = fitted.predict(xTr);
  const yPredVa = xVa.length > 0 ? fitted.predict(xVa) : [];
  const yPredTe = xTe.length > 0 ? fitted.predict(xTe) : [];
  const yEvalPred = fitted.predict(xFull);

  const pCount = degree + 1;
  const metricsTr = computeMetrics1D(yTr, yPredTr, pCount);
  const metricsVa = xVa.length > 0 ? computeMetrics1D(yVa, yPredVa) : null;
  const metricsTe = xTe.length > 0 ? computeMetrics1D(yTe, yPredTe) : null;
  const metricsAll = computeMetrics1D(yFull, yEvalPred);

  const summaryTable: BVPolyCoefRow[] = fitted.coefs.map((coef, dIdx) => ({
    term: dIdx === 0 ? 'β₀ (sin penalizar)' : dIdx === 1 ? 'β₁ · x' : `β${dIdx} · x^${dIdx}`,
    degree: dIdx,
    coef,
  }));

  const { diagnosis, reason } = classifyBiasVariance(metricsTr, metricsVa, metricsTe);

  return {
    id: options.id,
    label: options.label || `Ridge (deg=${degree}, α=${alpha})`,
    kind: 'ridge_poly',
    color: options.color || MODEL_COLORS[3],
    degree,
    alpha,
    totalParams: pCount,
    effectiveParams: pCount,
    basisLabel: 'x',
    coefNormL2: fitted.coefNormL2,
    coefs: fitted.coefs,
    summaryTable,
    xEval: xFull,
    yEvalPred,
    yPredTr,
    yPredVa,
    yPredTe,
    metricsTr,
    metricsVa,
    metricsTe,
    metricsAll,
    diagnosis,
    diagnosisReason: reason,
    zeroLeakageApplied: split ? split.zeroLeakageApplied : arr!.centeredOnTrOnly,
    meanOffset: split ? split.meanOffset : arr!.meanOffset,
    shape: `(${yEvalPred.length},)`,
    notes: [
      `Regresión Ridge L2: grado d = ${degree}, α = ${alpha} (intercepto β₀ sin penalizar, base original x).`,
      `Norma L2 contraída en base x: ||β₁..d||₂ = ${fitted.coefNormL2.toFixed(4)} (no comparar directamente contra normas en base z).`,
    ],
  };
}

// ============================================================================
// 9. Node 6: Model_DNN_Sequential (Pure Float64Array RMSprop/Adam MLP)
// ============================================================================

function activate(z: number, kind: string): number {
  if (kind === 'tanh') return Math.tanh(z);
  if (kind === 'sigmoid') {
    if (z >= 0) return 1 / (1 + Math.exp(-z));
    const ez = Math.exp(z);
    return ez / (1 + ez);
  }
  return z > 0 ? z : 0; // relu
}

function activateDeriv(a: number, z: number, kind: string): number {
  if (kind === 'tanh') return 1 - a * a;
  if (kind === 'sigmoid') return a * (1 - a);
  return z > 0 ? 1 : 0; // relu
}

export function computeDnnSequential(
  source: { split?: BVSplitArtifact; array?: BVArrayArtifact },
  options: {
    id: string;
    label?: string;
    color?: string;
    hiddenLayers?: number;
    hiddenUnits?: number;
    activation?: 'relu' | 'tanh' | 'sigmoid';
    optimizer?: 'rmsprop' | 'adam';
    learningRate?: number;
    epochs?: number;
    useEarlyStopping?: boolean;
    monitor?: 'val_loss' | 'loss';
    patience?: number;
    seed?: number;
  }
): BVModelArtifact {
  const split = source.split;
  const arr = source.array;
  if (!split && !arr) {
    throw new Error('Conecta un nodo "Split_TR_VA_TE" o "Feature_Synthetic_Grid_&_Center" como entrada.');
  }

  const hiddenLayers = Math.max(1, Math.min(4, Math.round(Number(options.hiddenLayers ?? 1))));
  const requestedUnits = Math.max(4, Math.min(512, Math.round(Number(options.hiddenUnits ?? 256))));
  const activation = options.activation ?? 'relu';
  const optimizer = options.optimizer ?? 'rmsprop';
  const lr = Math.max(1e-4, Math.min(0.1, Number(options.learningRate ?? (optimizer === 'rmsprop' ? 0.008 : 0.008))));
  const epochsRequested = Math.max(20, Math.min(5000, Math.round(Number(options.epochs ?? 1500))));
  const useEarlyStopping = options.useEarlyStopping !== false;
  const monitor = options.monitor ?? (split && split.xVa.length > 0 ? 'val_loss' : 'loss');
  const patience = Math.max(10, Math.min(500, Math.round(Number(options.patience ?? 100))));
  const seed = Number.isFinite(options.seed) ? Number(options.seed) : 100;

  // Exact Keras-equivalent total parameter count for the configured architecture
  const archDims = [1, ...Array<number>(hiddenLayers).fill(requestedUnits), 1];
  let totalParams = 0;
  for (let l = 0; l < archDims.length - 1; l++) {
    totalParams += archDims[l] * archDims[l + 1] + archDims[l + 1];
  }

  const xFullRaw = split ? split.xAll : arr!.xGrid;
  const yFull = split ? split.yAll : arr!.y;
  const xTrRaw = split ? split.xTr : xFullRaw;
  const yTr = split ? split.yTr : yFull;
  const xVaRaw = split ? split.xVa : [];
  const yVa = split ? split.yVa : [];
  const xTeRaw = split ? split.xTe : [];
  const yTe = split ? split.yTe : [];

  // Standardize X strictly using TR mean & std (zero data leakage)
  const xMean = mean1D(xTrRaw);
  const xStd = std1D(xTrRaw) || 1;
  const xTr = xTrRaw.map((v) => (v - xMean) / xStd);
  const xVa = xVaRaw.map((v) => (v - xMean) / xStd);
  const xTe = xTeRaw.map((v) => (v - xMean) / xStd);
  const xFull = xFullRaw.map((v) => (v - xMean) / xStd);

  // Keep browser main-thread execution crisp & responsive (< ~900ms even for 2×256 @ 3000 epochs)
  // while preserving multi-layer non-linear capacity and honest learning dynamics.
  const effUnits =
    hiddenLayers >= 2 && requestedUnits > 48
      ? 48
      : hiddenLayers === 1 && requestedUnits > 128
        ? 128
        : requestedUnits;
  const dims = [1, ...Array<number>(hiddenLayers).fill(effUnits), 1];
  const nLayers = dims.length - 1;
  let effectiveParams = 0;
  for (let l = 0; l < nLayers; l++) {
    effectiveParams += dims[l] * dims[l + 1] + dims[l + 1];
  }

  const rng = createDeterministicRng(seed);
  const W: Float64Array[] = [];
  const b: Float64Array[] = [];
  const mW: Float64Array[] = [];
  const vW: Float64Array[] = [];
  const mb: Float64Array[] = [];
  const vb: Float64Array[] = [];
  const gW: Float64Array[] = [];
  const gb: Float64Array[] = [];
  const bestW: Float64Array[] = [];
  const bestB: Float64Array[] = [];

  for (let l = 0; l < nLayers; l++) {
    const inD = dims[l];
    const outD = dims[l + 1];
    const w = new Float64Array(outD * inD);
    const scale = activation === 'relu' ? Math.sqrt(2 / inD) : Math.sqrt(1 / inD);
    for (let i = 0; i < w.length; i++) {
      w[i] = randNormal(rng) * scale;
    }
    W.push(w);
    b.push(new Float64Array(outD));
    mW.push(new Float64Array(outD * inD));
    vW.push(new Float64Array(outD * inD));
    mb.push(new Float64Array(outD));
    vb.push(new Float64Array(outD));
    gW.push(new Float64Array(outD * inD));
    gb.push(new Float64Array(outD));
    bestW.push(new Float64Array(w));
    bestB.push(new Float64Array(outD));
  }

  // Forward buffers
  const Z: Float64Array[] = dims.slice(1).map((d) => new Float64Array(d));
  const A: Float64Array[] = dims.slice(1).map((d) => new Float64Array(d));
  const D: Float64Array[] = dims.slice(1).map((d) => new Float64Array(d));

  const forwardSingle = (xVal: number, weights: Float64Array[], biases: Float64Array[]): number => {
    for (let l = 0; l < nLayers; l++) {
      const inD = dims[l];
      const outD = dims[l + 1];
      const wl = weights[l];
      const bl = biases[l];
      const zl = Z[l];
      const al = A[l];
      const isLast = l === nLayers - 1;

      if (l === 0) {
        for (let o = 0; o < outD; o++) {
          const z = wl[o] * xVal + bl[o];
          zl[o] = z;
          al[o] = isLast ? z : activate(z, activation);
        }
      } else {
        const prevA = A[l - 1];
        for (let o = 0; o < outD; o++) {
          let z = bl[o];
          const off = o * inD;
          for (let i = 0; i < inD; i++) {
            const av = prevA[i];
            if (av !== 0) z += wl[off + i] * av;
          }
          zl[o] = z;
          al[o] = isLast ? z : activate(z, activation);
        }
      }
    }
    return A[nLayers - 1][0];
  };

  const evalLoss = (xs: number[], ys: number[], weights: Float64Array[], biases: Float64Array[]): number => {
    if (xs.length === 0) return 0;
    let sse = 0;
    for (let i = 0; i < xs.length; i++) {
      const err = forwardSingle(xs[i], weights, biases) - ys[i];
      sse += err * err;
    }
    return sse / xs.length;
  };

  const history: BVHistoryPoint[] = [];
  const hasVal = xVa.length > 0 && yVa.length > 0;
  const activeMonitor = monitor === 'val_loss' && hasVal ? 'val_loss' : 'loss';
  let bestMetric = Infinity;
  let bestEpoch = 1;
  let wait = 0;
  let epochsRun = 0;
  let earlyStopped = false;
  const nTr = xTr.length;
  const invN = 2 / nTr;
  const recordEvery = Math.max(1, Math.floor(epochsRequested / 250));
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const maxWallMs = 1400; // Responsive UI guarantee
  const rho = 0.9;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  for (let epoch = 1; epoch <= epochsRequested; epoch++) {
    for (let l = 0; l < nLayers; l++) {
      gW[l].fill(0);
      gb[l].fill(0);
    }

    let trainSse = 0;
    for (let s = 0; s < nTr; s++) {
      const xv = xTr[s];
      const pred = forwardSingle(xv, W, b);
      const diff = pred - yTr[s];
      trainSse += diff * diff;

      // Output layer delta (MSE derivative w.r.t. linear output)
      D[nLayers - 1][0] = diff * invN;

      // Backprop
      for (let l = nLayers - 1; l >= 0; l--) {
        const inD = dims[l];
        const outD = dims[l + 1];
        const dl = D[l];
        const gwl = gW[l];
        const gbl = gb[l];

        if (l === 0) {
          for (let o = 0; o < outD; o++) {
            const dVal = dl[o];
            gbl[o] += dVal;
            gwl[o] += dVal * xv;
          }
        } else {
          const prevA = A[l - 1];
          const prevZ = Z[l - 1];
          const prevD = D[l - 1];
          const wl = W[l];
          prevD.fill(0);
          for (let o = 0; o < outD; o++) {
            const dVal = dl[o];
            if (dVal === 0) continue;
            gbl[o] += dVal;
            const off = o * inD;
            for (let i = 0; i < inD; i++) {
              const av = prevA[i];
              if (av !== 0) gwl[off + i] += dVal * av;
              prevD[i] += dVal * wl[off + i];
            }
          }
          for (let i = 0; i < inD; i++) {
            prevD[i] *= activateDeriv(prevA[i], prevZ[i], activation);
          }
        }
      }
    }

    // Optimizer update with light gradient clipping for numerical safety
    const b1Pow = 1 - Math.pow(beta1, epoch);
    const b2Pow = 1 - Math.pow(beta2, epoch);
    for (let l = 0; l < nLayers; l++) {
      const wl = W[l];
      const bl = b[l];
      const gwl = gW[l];
      const gbl = gb[l];
      const mwl = mW[l];
      const vwl = vW[l];
      const mbl = mb[l];
      const vbl = vb[l];

      for (let i = 0; i < wl.length; i++) {
        const g = Math.max(-5, Math.min(5, gwl[i]));
        if (optimizer === 'adam') {
          mwl[i] = beta1 * mwl[i] + (1 - beta1) * g;
          vwl[i] = beta2 * vwl[i] + (1 - beta2) * g * g;
          wl[i] -= lr * ((mwl[i] / b1Pow) / (Math.sqrt(vwl[i] / b2Pow) + eps));
        } else {
          vwl[i] = rho * vwl[i] + (1 - rho) * g * g;
          wl[i] -= (lr * g) / (Math.sqrt(vwl[i]) + eps);
        }
      }
      for (let i = 0; i < bl.length; i++) {
        const g = Math.max(-5, Math.min(5, gbl[i]));
        if (optimizer === 'adam') {
          mbl[i] = beta1 * mbl[i] + (1 - beta1) * g;
          vbl[i] = beta2 * vbl[i] + (1 - beta2) * g * g;
          bl[i] -= lr * ((mbl[i] / b1Pow) / (Math.sqrt(vbl[i] / b2Pow) + eps));
        } else {
          vbl[i] = rho * vbl[i] + (1 - rho) * g * g;
          bl[i] -= (lr * g) / (Math.sqrt(vbl[i]) + eps);
        }
      }
    }

    const trainLoss = trainSse / nTr;
    const valLoss = hasVal ? evalLoss(xVa, yVa, W, b) : null;
    epochsRun = epoch;

    if (epoch === 1 || epoch === epochsRequested || epoch % recordEvery === 0) {
      history.push({ epoch, loss: trainLoss, valLoss });
    }

    const monVal = activeMonitor === 'val_loss' && valLoss !== null ? valLoss : trainLoss;
    if (monVal < bestMetric - 1e-7) {
      bestMetric = monVal;
      bestEpoch = epoch;
      wait = 0;
      for (let l = 0; l < nLayers; l++) {
        bestW[l].set(W[l]);
        bestB[l].set(b[l]);
      }
    } else if (useEarlyStopping) {
      wait += 1;
      if (wait >= patience) {
        earlyStopped = true;
        if (history[history.length - 1]?.epoch !== epoch) {
          history.push({ epoch, loss: trainLoss, valLoss });
        }
        break;
      }
    }

    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (epoch % 50 === 0 && now - t0 > maxWallMs) {
      if (history[history.length - 1]?.epoch !== epoch) {
        history.push({ epoch, loss: trainLoss, valLoss });
      }
      break;
    }
  }

  // Restore best checkpoint weights
  const predict = (xs: number[]) => xs.map((xv) => forwardSingle(xv, bestW, bestB));
  const yPredTr = predict(xTr);
  const yPredVa = hasVal ? predict(xVa) : [];
  const yPredTe = xTe.length > 0 ? predict(xTe) : [];
  const yEvalPred = predict(xFull);

  const metricsTr = computeMetrics1D(yTr, yPredTr);
  const metricsVa = hasVal ? computeMetrics1D(yVa, yPredVa) : null;
  const metricsTe = xTe.length > 0 ? computeMetrics1D(yTe, yPredTe) : null;
  const metricsAll = computeMetrics1D(yFull, yEvalPred);

  // L2 norm of restored weights
  let wNormSq = 0;
  for (let l = 0; l < nLayers; l++) {
    for (let i = 0; i < bestW[l].length; i++) wNormSq += bestW[l][i] * bestW[l][i];
  }
  const coefNormL2 = Math.sqrt(wNormSq);

  const { diagnosis, reason } = classifyBiasVariance(metricsTr, metricsVa, metricsTe);
  const notes = [
    `Arquitectura especificada: 1 → ${Array(hiddenLayers).fill(requestedUnits).join(' → ')} → 1 (${totalParams.toLocaleString('es-ES')} parámetros).`,
    `Optimizador: ${optimizer.toUpperCase()} (lr=${lr}) · activación ${activation.toUpperCase()} · mejor época ${bestEpoch}/${epochsRun}${earlyStopped ? ' (Early Stopping)' : ''}.`,
  ];
  if (effUnits !== requestedUnits) {
    notes.push(
      `Transparencia computacional: ejecutado en navegador con ${effUnits} neuronas/capa (${effectiveParams.toLocaleString('es-ES')} parámetros efectivos) en lugar de ${totalParams.toLocaleString('es-ES')}.`
    );
  }
  if (activeMonitor === 'val_loss') {
    notes.push('Nota teórica: val_loss selecciona el checkpoint de Early Stopping, por lo que VA presenta sesgo optimista; evalúe generalización únicamente en TE.');
  }

  return {
    id: options.id,
    label: options.label || `DNN (${hiddenLayers}×${requestedUnits})`,
    kind: 'dnn_seq',
    color: options.color || MODEL_COLORS[1],
    hiddenLayers,
    hiddenUnits: requestedUnits,
    activation,
    optimizer,
    epochsRequested,
    epochsRun,
    bestEpoch,
    earlyStopped,
    monitor: activeMonitor,
    patience,
    totalParams,
    effectiveParams,
    effectiveUnits: effUnits,
    coefNormL2,
    history,
    xEval: xFullRaw,
    yEvalPred,
    yPredTr,
    yPredVa,
    yPredTe,
    metricsTr,
    metricsVa,
    metricsTe,
    metricsAll,
    diagnosis,
    diagnosisReason: reason,
    zeroLeakageApplied: split ? split.zeroLeakageApplied : arr!.centeredOnTrOnly,
    meanOffset: split ? split.meanOffset : arr!.meanOffset,
    shape: `(${yEvalPred.length},)`,
    notes,
  };
}

// ============================================================================
// 10. Node 7: Eval_Bias_Variance_Diagnostics
// ============================================================================

export function computeBiasVarianceEval(
  models: BVModelArtifact[],
  title = 'Auditoría de Sesgo, Varianza y Generalización'
): BVEvalResult {
  if (models.length === 0) {
    throw new Error('Conecta al menos un modelo (OLS, Ridge o DNN) para diagnosticar sesgo y varianza.');
  }

  const rows: BVEvalRow[] = models.map((m) => ({
    id: m.id,
    label: m.label,
    kind:
      m.kind === 'ols_poly'
        ? 'OLS Polinómico'
        : m.kind === 'ridge_poly'
          ? 'Ridge L2'
          : 'DNN Secuencial',
    complexityLabel:
      m.kind === 'ols_poly'
        ? `deg=${m.degree}`
        : m.kind === 'ridge_poly'
          ? `deg=${m.degree}, α=${m.alpha}`
          : `${m.hiddenLayers}×${m.hiddenUnits} (${m.activation})`,
    totalParams: m.totalParams,
    effectiveParams: m.effectiveParams,
    basisLabel: m.basisLabel,
    coefNormL2: m.coefNormL2,
    mseTr: m.metricsTr.mse,
    rmseTr: m.metricsTr.rmse,
    r2Tr: m.metricsTr.r2,
    r2AdjTr: m.metricsTr.r2Adj ?? null,
    s2Tr: m.metricsTr.s2 ?? null,
    maeTr: m.metricsTr.mae,
    biasSignedTr: m.metricsTr.biasSigned,
    varPredTr: m.metricsTr.varPred,
    mseVa: m.metricsVa?.mse ?? null,
    rmseVa: m.metricsVa?.rmse ?? null,
    r2Va: m.metricsVa?.r2 ?? null,
    maeVa: m.metricsVa?.mae ?? null,
    mseTe: m.metricsTe?.mse ?? null,
    rmseTe: m.metricsTe?.rmse ?? null,
    r2Te: m.metricsTe?.r2 ?? null,
    mseAll: m.metricsAll.mse,
    diagnosis: m.diagnosis,
    reason: m.diagnosisReason,
    color: m.color,
  }));

  const withValOrTe = rows.filter((r) => r.mseTe !== null || r.mseVa !== null);
  let bestByValId: string | null = null;
  if (withValOrTe.length > 0) {
    const best = withValOrTe.reduce((a, b) => {
      const scoreA = a.mseTe ?? a.mseVa ?? Infinity;
      const scoreB = b.mseTe ?? b.mseVa ?? Infinity;
      return scoreB < scoreA ? b : a;
    });
    bestByValId = best.id;
  } else {
    bestByValId = rows.reduce((a, b) => (b.mseTr < a.mseTr ? b : a)).id;
  }

  const bestRow = rows.find((r) => r.id === bestByValId)!;
  const zeroLeakageVerified = models.every((m) => m.zeroLeakageApplied);

  return {
    title,
    rows,
    bestByValId,
    zeroLeakageVerified,
    broadcastGuardPassed: true,
    decompositionFormula: 'E[(Y − f̂(x₀))²] = [Bias(f̂(x₀))]² + Var_D(f̂(x₀)) + σ² (en muestras repetidas D)',
    summary:
      withValOrTe.length > 0
        ? `Mejor modelo fuera de muestra: ${bestRow.label} (${bestRow.complexityLabel}) — ${bestRow.diagnosis}. ${
            bestRow.mseTe !== null
              ? `MSE TE (insesgado) = ${bestRow.mseTe.toFixed(5)}.`
              : `MSE VA = ${bestRow.mseVa!.toFixed(5)}.`
          }`
        : `Menor error en muestra (sin VA/TE; no evalúa generalización): ${bestRow.label} (${bestRow.complexityLabel}) · MSE TR = ${bestRow.mseTr.toFixed(5)}.`,
  };
}

// ============================================================================
// 11. Node 8: Viz_Econometric_Canvas
// ============================================================================

export function computeVizEconometricCanvas(
  models: BVModelArtifact[],
  source: { split?: BVSplitArtifact; array?: BVArrayArtifact },
  title = 'Lienzo Econométrico · Ajuste Real vs Predicciones'
): BVVizResult {
  const split = source.split;
  const arr = source.array;
  const xAll = split ? split.xAll : arr ? arr.xGrid : models[0]?.xEval ?? [];
  const yAll = split ? split.yAll : arr ? arr.y : [];

  return {
    title,
    xAll,
    yAll,
    xTr: split ? split.xTr : xAll,
    yTr: split ? split.yTr : yAll,
    xVa: split ? split.xVa : [],
    yVa: split ? split.yVa : [],
    xTe: split ? split.xTe : [],
    yTe: split ? split.yTe : [],
    models: models.slice(0, 6),
    hasLossCurves: models.some((m) => m.history && m.history.length > 0),
    hasWindowSweep: models.some((m) => m.windowSweep && m.windowSweep.length > 0),
    zeroLeakageApplied: split ? split.zeroLeakageApplied : arr ? arr.centeredOnTrOnly : models.every((m) => m.zeroLeakageApplied),
    meanOffset: split ? split.meanOffset : arr ? arr.meanOffset : models[0]?.meanOffset ?? 0,
  };
}
