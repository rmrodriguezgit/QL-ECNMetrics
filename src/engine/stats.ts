import {
  ACFResult,
  ADFResult,
  ARIMAResult,
  BoxplotResult,
  CoefficientRow,
  DataRow,
  Dataset,
  DescribeColumnStat,
  DiagnosticsResult,
  HistogramResult,
  KMeansResult,
  MatrixResult,
  MeanCIResult,
  NormalityColumnResult,
  PairedTestResult,
  PCAResult,
  RegressionResult,
  ScatterResult,
  TimePlotResult,
} from './types';

// Deterministic Mulberry32 PRNG
export function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randNormal(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

// Extract numeric values from a column
export function getNumericValues(rows: DataRow[], col: string): number[] {
  const out: number[] = [];
  for (const row of rows) {
    const v = row[col];
    if (typeof v === 'number' && Number.isFinite(v)) {
      out.push(v);
    }
  }
  return out;
}

export function countMissing(rows: DataRow[], col: string): number {
  let m = 0;
  for (const row of rows) {
    const v = row[col];
    if (v === null || v === undefined || v === '' || (typeof v === 'number' && !Number.isFinite(v))) {
      m++;
    }
  }
  return m;
}

export function mean(values: number[]): number {
  if (!values.length) return NaN;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

export function variance(values: number[], ddof = 1): number {
  if (values.length <= ddof) return NaN;
  const m = mean(values);
  return values.reduce((acc, v) => acc + (v - m) ** 2, 0) / (values.length - ddof);
}

export function std(values: number[], ddof = 1): number {
  const v = variance(values, ddof);
  return Number.isFinite(v) ? Math.sqrt(v) : NaN;
}

export function quantile(sorted: number[], p: number): number {
  if (!sorted.length) return NaN;
  if (sorted.length === 1) return sorted[0];
  const idx = p * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function skewness(values: number[]): number {
  const n = values.length;
  if (n < 3) return 0;
  const m = mean(values);
  const s = std(values, 0);
  if (!s) return 0;
  return values.reduce((acc, v) => acc + ((v - m) / s) ** 3, 0) / n;
}

// Excess kurtosis (normal = 0)
export function excessKurtosis(values: number[]): number {
  const n = values.length;
  if (n < 4) return 0;
  const m = mean(values);
  const s = std(values, 0);
  if (!s) return 0;
  return values.reduce((acc, v) => acc + ((v - m) / s) ** 4, 0) / n - 3;
}

// ---- Probability Distributions ----

export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export function normalCdf(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

// Acklam inverse normal approximation
export function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416,
  ];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  if (p < pLow) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    );
  }
  if (p <= pHigh) {
    const q = p - 0.5;
    const r = q * q;
    return (
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    );
  }
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return -(
    (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
    ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
  );
}

function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const x = z - 1;
  let a = p[0];
  for (let i = 1; i < g + 2; i++) {
    a += p[i] / (x + i);
  }
  const t = x + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

function betacf(a: number, b: number, x: number): number {
  const maxIter = 200;
  const eps = 3e-12;
  const fpMin = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

export function betaInc(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

export function studentTPValue(t: number, df: number): number {
  if (!Number.isFinite(t) || df <= 0) return NaN;
  const x = df / (df + t * t);
  return Math.max(0, Math.min(1, betaInc(x, df / 2, 0.5)));
}

export function studentTCrit(alphaTwoSided: number, df: number): number {
  // Binary search using studentTPValue
  let lo = 0;
  let hi = 20;
  for (let i = 0; i < 60; i++) {
    const mid = (lo + hi) / 2;
    if (studentTPValue(mid, df) > alphaTwoSided) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

export function fPValue(f: number, df1: number, df2: number): number {
  if (!Number.isFinite(f) || f < 0 || df1 <= 0 || df2 <= 0) return NaN;
  const x = df2 / (df2 + df1 * f);
  return Math.max(0, Math.min(1, betaInc(x, df2 / 2, df1 / 2)));
}

export function fCrit(alpha: number, df1: number, df2: number): number {
  if (df1 <= 0 || df2 <= 0 || alpha <= 0 || alpha >= 1) return NaN;
  let lo = 0;
  let hi = 20;
  while (hi < 1e6 && fPValue(hi, df1, df2) > alpha) hi *= 2;
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (fPValue(mid, df1, df2) > alpha) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// Regularized lower incomplete gamma P(a, x)
function gammaLowerP(a: number, x: number): number {
  if (x <= 0) return 0;
  if (x < a + 1) {
    let sum = 1 / a;
    let term = sum;
    for (let n = 1; n < 200; n++) {
      term *= x / (a + n);
      sum += term;
      if (Math.abs(term) < Math.abs(sum) * 1e-12) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }
  // Lentz continued fraction for Q(a, x) = 1 - P(a, x)
  const fpMin = 1e-30;
  let b = x + 1 - a;
  let c = 1 / fpMin;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 200; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = b + an / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-12) break;
  }
  const q = Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
  return Math.max(0, Math.min(1, 1 - q));
}

export function chi2PValue(stat: number, df: number): number {
  if (!Number.isFinite(stat) || stat < 0 || df <= 0) return 1;
  if (df === 2) return Math.exp(-stat / 2);
  return Math.max(0, Math.min(1, 1 - gammaLowerP(df / 2, stat / 2)));
}

export function chi2Crit(alpha: number, df: number): number {
  if (df <= 0 || alpha <= 0 || alpha >= 1) return NaN;
  if (df === 2) return -2 * Math.log(alpha);
  let lo = 0;
  let hi = Math.max(20, df * 3);
  while (hi < 1e6 && chi2PValue(hi, df) > alpha) hi *= 2;
  for (let i = 0; i < 64; i++) {
    const mid = (lo + hi) / 2;
    if (chi2PValue(mid, df) > alpha) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// ---- Linear Algebra ----

export function transpose(A: number[][]): number[][] {
  if (!A.length) return [];
  const rows = A.length;
  const cols = A[0].length;
  const T: number[][] = Array.from({ length: cols }, () => new Array(rows));
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < cols; j++) {
      T[j][i] = A[i][j];
    }
  }
  return T;
}

export function matmul(A: number[][], B: number[][]): number[][] {
  const m = A.length;
  const n = A[0].length;
  const p = B[0].length;
  const C: number[][] = Array.from({ length: m }, () => new Array(p).fill(0));
  for (let i = 0; i < m; i++) {
    for (let k = 0; k < n; k++) {
      const aik = A[i][k];
      for (let j = 0; j < p; j++) {
        C[i][j] += aik * B[k][j];
      }
    }
  }
  return C;
}

export function matVec(A: number[][], v: number[]): number[] {
  return A.map((row) => row.reduce((acc, val, j) => acc + val * v[j], 0));
}

export function invertMatrix(M: number[][]): number[][] {
  const n = M.length;
  const A: number[][] = M.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let i = 0; i < n; i++) {
    let pivotRow = i;
    let maxAbs = Math.abs(A[i][i]);
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(A[r][i]) > maxAbs) {
        maxAbs = Math.abs(A[r][i]);
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) {
      throw new Error('La matriz XᵀX es singular o presenta colinealidad exacta.');
    }
    if (pivotRow !== i) {
      [A[i], A[pivotRow]] = [A[pivotRow], A[i]];
    }
    const pivot = A[i][i];
    for (let j = 0; j < 2 * n; j++) {
      A[i][j] /= pivot;
    }
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const factor = A[r][i];
      for (let j = 0; j < 2 * n; j++) {
        A[r][j] -= factor * A[i][j];
      }
    }
  }
  return A.map((row) => row.slice(n));
}

// Jacobi eigenvalue algorithm for symmetric matrices
export function jacobiEigen(S: number[][], maxIter = 100): { values: number[]; vectors: number[][] } {
  const n = S.length;
  const A = S.map((r) => [...r]);
  const V: number[][] = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))
  );
  for (let iter = 0; iter < maxIter * n * n; iter++) {
    let p = 0;
    let q = 1;
    let maxVal = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        if (Math.abs(A[i][j]) > maxVal) {
          maxVal = Math.abs(A[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxVal < 1e-10) break;
    const diff = A[q][q] - A[p][p];
    const t =
      Math.abs(A[p][q]) < Math.abs(diff) * 1e-36
        ? A[p][q] / diff
        : Math.sign(diff >= 0 ? 1 : -1) /
          (Math.abs(diff) / (2 * Math.abs(A[p][q])) +
            Math.sqrt((diff / (2 * A[p][q])) ** 2 + 1)) *
          Math.sign(A[p][q]);
    const theta = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    void t;
    for (let i = 0; i < n; i++) {
      if (i !== p && i !== q) {
        const aip = A[i][p];
        const aiq = A[i][q];
        A[i][p] = A[p][i] = c * aip - s * aiq;
        A[i][q] = A[q][i] = s * aip + c * aiq;
      }
    }
    const app = A[p][p];
    const aqq = A[q][q];
    const apq = A[p][q];
    A[p][p] = c * c * app - 2 * s * c * apq + s * s * aqq;
    A[q][q] = s * s * app + 2 * s * c * apq + c * c * aqq;
    A[p][q] = A[q][p] = 0;
    for (let i = 0; i < n; i++) {
      const vip = V[i][p];
      const viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }
  const pairs = Array.from({ length: n }, (_, i) => ({
    val: A[i][i],
    vec: V.map((row) => row[i]),
  })).sort((a, b) => b.val - a.val);
  return {
    values: pairs.map((p) => p.val),
    vectors: pairs.map((p) => p.vec),
  };
}

// ---- Core Descriptive & Exploratory Stats ----

export function describeDataset(dataset: Dataset): DescribeColumnStat[] {
  return dataset.numericColumns.map((col) => {
    const vals = getNumericValues(dataset.rows, col).sort((a, b) => a - b);
    const missing = countMissing(dataset.rows, col);
    if (!vals.length) {
      return {
        column: col,
        n: 0,
        missing,
        mean: NaN,
        std: NaN,
        min: NaN,
        q1: NaN,
        median: NaN,
        q3: NaN,
        max: NaN,
        iqr: NaN,
        skewness: NaN,
        kurtosis: NaN,
      };
    }
    const q1 = quantile(vals, 0.25);
    const q3 = quantile(vals, 0.75);
    return {
      column: col,
      n: vals.length,
      missing,
      mean: mean(vals),
      std: std(vals, 1),
      min: vals[0],
      q1,
      median: quantile(vals, 0.5),
      q3,
      max: vals[vals.length - 1],
      iqr: q3 - q1,
      skewness: skewness(vals),
      kurtosis: excessKurtosis(vals),
    };
  });
}

export function computeHistogram(dataset: Dataset, column: string, binsCount = 12): HistogramResult {
  const vals = getNumericValues(dataset.rows, column);
  const missing = countMissing(dataset.rows, column);
  if (vals.length < 2) {
    throw new Error(`La columna "${column}" necesita al menos 2 valores numéricos válidos.`);
  }
  const k = Math.max(4, Math.min(40, Math.round(binsCount)));
  const minVal = Math.min(...vals);
  const maxVal = Math.max(...vals);
  const span = maxVal - minVal || 1;
  const width = span / k;
  const counts = new Array(k).fill(0);
  for (const v of vals) {
    const idx = Math.min(k - 1, Math.floor((v - minVal) / width));
    counts[idx]++;
  }
  return {
    column,
    n: vals.length,
    missing,
    mean: mean(vals),
    std: std(vals, 1),
    bins: counts.map((count, i) => ({
      x0: minVal + i * width,
      x1: minVal + (i + 1) * width,
      count,
      density: count / (vals.length * width),
    })),
  };
}

export function computeBoxplot(
  dataset: Dataset,
  column: string,
  opts: {
    title?: string;
    yLabel?: string;
    color?: string;
    operator?: string;
    threshold?: number;
  } = {}
): { result: BoxplotResult; dataset: Dataset } {
  const rawVals = getNumericValues(dataset.rows, column);
  const missing = countMissing(dataset.rows, column);
  if (rawVals.length < 4) {
    throw new Error(`La columna "${column}" necesita al menos 4 observaciones numéricas.`);
  }
  const sorted = [...rawVals].sort((a, b) => a - b);
  const q1 = quantile(sorted, 0.25);
  const median = quantile(sorted, 0.5);
  const q3 = quantile(sorted, 0.75);
  const iqr = q3 - q1;
  const lowerFence = q1 - 1.5 * iqr;
  const upperFence = q3 + 1.5 * iqr;
  const inside = sorted.filter((v) => v >= lowerFence && v <= upperFence);
  const lowerWhisker = inside.length ? inside[0] : sorted[0];
  const upperWhisker = inside.length ? inside[inside.length - 1] : sorted[sorted.length - 1];
  const outliers = sorted.filter((v) => v < lowerFence || v > upperFence);
  const origMean = mean(rawVals);

  let nextDataset = dataset;
  let replacement: BoxplotResult['replacement'] | undefined;
  const op = opts.operator && opts.operator !== 'none' ? opts.operator : null;
  if (op && typeof opts.threshold === 'number' && Number.isFinite(opts.threshold)) {
    const thr = opts.threshold;
    let replacedCount = 0;
    const match = (v: number) => {
      if (op === '>') return v > thr;
      if (op === '>=') return v >= thr;
      if (op === '<') return v < thr;
      if (op === '<=') return v <= thr;
      if (op === '==') return Math.abs(v - thr) < 1e-9;
      if (op === '!=') return Math.abs(v - thr) >= 1e-9;
      return false;
    };
    const nextRows = dataset.rows.map((row) => {
      const v = row[column];
      if (typeof v === 'number' && Number.isFinite(v) && match(v)) {
        replacedCount++;
        return { ...row, [column]: Number(origMean.toFixed(6)) };
      }
      return row;
    });
    nextDataset = { ...dataset, rows: nextRows };
    replacement = {
      operator: op,
      threshold: thr,
      replacedCount,
      originalMean: origMean,
    };
  }

  return {
    result: {
      column,
      title: opts.title || `Boxplot de ${column}`,
      yLabel: opts.yLabel || column,
      color: opts.color || '#6cc9ac',
      n: rawVals.length,
      missing,
      min: sorted[0],
      q1,
      median,
      q3,
      max: sorted[sorted.length - 1],
      iqr,
      lowerFence,
      upperFence,
      lowerWhisker,
      upperWhisker,
      outliers,
      mean: origMean,
      replacement,
    },
    dataset: nextDataset,
  };
}

export function computeCorrelationOrCovariance(
  dataset: Dataset,
  columns: string[],
  kind: 'correlation' | 'covariance'
): MatrixResult {
  const cols = columns.length ? columns.filter((c) => dataset.numericColumns.includes(c)) : dataset.numericColumns;
  if (cols.length < 2) {
    throw new Error('Se necesitan al menos 2 variables numéricas para calcular la matriz.');
  }
  const completeRows = dataset.rows.filter((row) =>
    cols.every((c) => typeof row[c] === 'number' && Number.isFinite(row[c]))
  );
  if (completeRows.length < 3) {
    throw new Error('Se necesitan al menos 3 observaciones completas.');
  }
  const n = completeRows.length;
  const series = cols.map((c) => completeRows.map((r) => r[c] as number));
  const means = series.map((s) => mean(s));
  const stds = series.map((s) => std(s, 1));
  const values = cols.map((_, i) =>
    cols.map((__, j) => {
      let cov = 0;
      for (let t = 0; t < n; t++) {
        cov += (series[i][t] - means[i]) * (series[j][t] - means[j]);
      }
      cov /= n - 1;
      if (kind === 'covariance') return cov;
      const denom = stds[i] * stds[j];
      return denom > 0 ? cov / denom : 0;
    })
  );
  return { kind, columns: cols, values, n };
}

export function computeNormalityForVector(column: string, rawVals: number[], missing = 0): NormalityColumnResult {
  const vals = rawVals.filter((v) => Number.isFinite(v));
  const n = vals.length;
  if (n < 5) {
    throw new Error(`La variable "${column}" requiere al menos 5 observaciones para evaluar normalidad.`);
  }
  const sorted = [...vals].sort((a, b) => a - b);
  const m = mean(vals);
  const s = std(vals, 1);
  const sk = skewness(vals);
  const kurt = excessKurtosis(vals);
  const jb = (n / 6) * (sk * sk + (kurt * kurt) / 4);
  const jbP = chi2PValue(jb, 2);

  // Q-Q normal order statistics & Shapiro-Francia / correlation W approximation
  const qq = sorted.map((sample, i) => ({
    theoretical: normalQuantile((i + 1 - 0.375) / (n + 0.25)),
    sample,
  }));
  const thMean = mean(qq.map((p) => p.theoretical));
  let num = 0;
  let denT = 0;
  let denS = 0;
  for (const p of qq) {
    const dt = p.theoretical - thMean;
    const ds = p.sample - m;
    num += dt * ds;
    denT += dt * dt;
    denS += ds * ds;
  }
  const r = denT > 0 && denS > 0 ? num / Math.sqrt(denT * denS) : 1;
  const W = Math.max(0, Math.min(1, r * r));
  // Royston-style p-value approximation for Shapiro-Francia W
  const ln1mW = Math.log(Math.max(1e-12, 1 - W));
  const logN = Math.log(n);
  const mu = -1.2725 + 1.0521 * (Math.log(logN) - logN);
  const sigma = 1.0308 - 0.26758 * (Math.log(logN) + 2 / logN);
  const z = (ln1mW - mu) / Math.max(0.1, sigma);
  const shapiroP = Math.max(0.0001, Math.min(0.9999, 1 - normalCdf(z)));

  return {
    column,
    n,
    missing,
    mean: m,
    std: s,
    skewness: sk,
    excessKurtosis: kurt,
    jarqueBera: jb,
    jbPValue: jbP,
    shapiroW: W,
    shapiroPValue: shapiroP,
    isNormal5pct: jbP >= 0.05 && shapiroP >= 0.05,
    qq,
  };
}

// ---- Regression Engines ----

function fmtNum(v: number, digits = 4): string {
  if (!Number.isFinite(v)) return 'NaN';
  return v.toFixed(digits);
}

function buildFormulaPopulation(yCol: string, xCols: string[]): string {
  const rhs = xCols.map((c, i) => `β${subscript(i + 1)}·${c}`).join(' + ');
  return `${yCol} = β₀ + ${rhs} + ε`;
}

function buildFormulaFitted(yCol: string, coeffs: CoefficientRow[]): string {
  if (!coeffs.length) return '';
  const parts: string[] = [fmtNum(coeffs[0].estimate, 3)];
  for (let i = 1; i < coeffs.length; i++) {
    const est = coeffs[i].estimate;
    const sign = est >= 0 ? ' + ' : ' − ';
    parts.push(`${sign}${fmtNum(Math.abs(est), 3)}·${coeffs[i].term}`);
  }
  return `${yCol}̂ = ${parts.join('')}`;
}

function subscript(n: number): string {
  const map = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
  return String(n)
    .split('')
    .map((ch) => map[Number(ch)] ?? ch)
    .join('');
}

export function computeDurbinWatson(residuals: number[]): number | null {
  if (residuals.length < 3) return null;
  let num = 0;
  let den = 0;
  for (let i = 0; i < residuals.length; i++) {
    den += residuals[i] * residuals[i];
    if (i > 0) {
      const d = residuals[i] - residuals[i - 1];
      num += d * d;
    }
  }
  return den > 0 ? num / den : null;
}

export function computeOLSFromArrays(
  y: number[],
  X: number[][], // each row starts with 1 (intercept)
  termNames: string[],
  yCol: string,
  xCols: string[],
  covariance: 'HC3' | 'classic' = 'HC3',
  kind: 'ols' | 'multiple_ols' = 'ols',
  includeVif = true
): RegressionResult {
  const n = y.length;
  const k = termNames.length;
  if (n <= k + 1) {
    throw new Error(`Muestra insuficiente: se requieren más de ${k + 1} observaciones completas (hay ${n}).`);
  }
  const XT = transpose(X);
  const XTX = matmul(XT, X);
  let XTXInv: number[][];
  try {
    XTXInv = invertMatrix(XTX);
  } catch {
    throw new Error(
      'No se pudo estimar OLS: existe colinealidad perfecta o una variable explicativa constante (varianza cero).'
    );
  }
  const XTy = matVec(XT, y);
  const beta = matVec(XTXInv, XTy);

  const fitted = X.map((row) => row.reduce((acc, val, j) => acc + val * beta[j], 0));
  const residuals = y.map((yi, i) => yi - fitted[i]);
  const yMean = mean(y);
  const ssr = residuals.reduce((acc, e) => acc + e * e, 0);
  const sst = y.reduce((acc, yi) => acc + (yi - yMean) ** 2, 0);
  const dfResid = n - k;
  const s2 = ssr / dfResid;
  const rmse = Math.sqrt(ssr / n);
  const r2 = sst > 0 ? Math.max(0, Math.min(1, 1 - ssr / sst)) : 0;
  const adjR2 = sst > 0 ? 1 - (ssr / dfResid) / (sst / (n - 1)) : 0;

  // Hat matrix diagonals h_ii
  const leverage = X.map((row) => {
    const tmp = matVec(XTXInv, row);
    return row.reduce((acc, val, j) => acc + val * tmp[j], 0);
  });

  // Covariance matrix
  let covMatrix: number[][];
  if (covariance === 'HC3') {
    const meat: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let i = 0; i < n; i++) {
      const denom = Math.max(0.05, 1 - leverage[i]);
      const wi = (residuals[i] / denom) ** 2;
      for (let a = 0; a < k; a++) {
        for (let b = 0; b < k; b++) {
          meat[a][b] += wi * X[i][a] * X[i][b];
        }
      }
    }
    covMatrix = matmul(matmul(XTXInv, meat), XTXInv);
  } else {
    covMatrix = XTXInv.map((row) => row.map((v) => v * s2));
  }

  // VIF for multiple regression (O(k): auxiliary regressions disable nested VIF recursion)
  const vifs: (number | undefined)[] = new Array(k).fill(undefined);
  if (includeVif && xCols.length >= 2) {
    for (let j = 1; j < k; j++) {
      const yj = X.map((r) => r[j]);
      const XOther = X.map((r) => r.filter((_, idx) => idx !== j));
      try {
        const sub = computeOLSFromArrays(
          yj,
          XOther,
          termNames.filter((_, idx) => idx !== j),
          termNames[j],
          xCols.filter((_, idx) => idx !== j - 1),
          'classic',
          'multiple_ols',
          false
        );
        vifs[j] = 1 / Math.max(1e-6, 1 - sub.r2);
      } catch {
        vifs[j] = undefined;
      }
    }
  }

  const tCrit = studentTCrit(0.05, dfResid);
  const coefficients: CoefficientRow[] = termNames.map((term, j) => {
    const se = Math.sqrt(Math.max(0, covMatrix[j][j]));
    const tStat = se > 0 ? beta[j] / se : 0;
    const pValue = se > 0 ? studentTPValue(tStat, dfResid) : 1;
    return {
      term,
      estimate: beta[j],
      stdError: se,
      tStat,
      pValue,
      ciLow: beta[j] - tCrit * se,
      ciHigh: beta[j] + tCrit * se,
      vif: vifs[j],
    };
  });

  const df1 = k - 1;
  const fStat = df1 > 0 && ssr > 0 ? ((sst - ssr) / df1) / (ssr / dfResid) : null;
  const fPValueVal = fStat !== null ? fPValue(Math.max(0, fStat), df1, dfResid) : null;
  const logLik = -0.5 * n * (Math.log(2 * Math.PI) + 1 + Math.log(Math.max(1e-12, ssr / n)));
  const aic = 2 * k - 2 * logLik;
  const bic = k * Math.log(n) - 2 * logLik;

  return {
    kind,
    yCol,
    xCols,
    covariance,
    n,
    k,
    dfResid,
    coefficients,
    r2,
    adjR2,
    fStat,
    fPValue: fPValueVal,
    rmse,
    ssr,
    sst,
    aic,
    bic,
    durbinWatson: computeDurbinWatson(residuals),
    logLik,
    residuals,
    fitted,
    actual: y,
    xMatrix: X,
    leverage,
    formulaPopulation: buildFormulaPopulation(yCol, xCols),
    formulaFitted: buildFormulaFitted(yCol, coefficients),
  };
}

export function computeOLS(
  dataset: Dataset,
  yCol: string,
  xCols: string[],
  covariance: 'HC3' | 'classic' = 'HC3'
): RegressionResult {
  const cleanX = Array.from(new Set(xCols.map((c) => c.trim()).filter((c) => c && c !== yCol)));
  if (!cleanX.length) {
    throw new Error('Selecciona al menos una variable explicativa diferente de y.');
  }
  const missingCols = [yCol, ...cleanX].filter((c) => !dataset.numericColumns.includes(c));
  if (missingCols.length > 0) {
    throw new Error(
      `Las columnas ${missingCols.join(', ')} no son numéricas o no existen en la tabla conectada (${dataset.numericColumns.join(', ')}).`
    );
  }
  const rows = dataset.rows.filter(
    (r) =>
      typeof r[yCol] === 'number' &&
      Number.isFinite(r[yCol]) &&
      cleanX.every((c) => typeof r[c] === 'number' && Number.isFinite(r[c]))
  );
  const dropped = dataset.rows.length - rows.length;
  const y = rows.map((r) => r[yCol] as number);
  const X = rows.map((r) => [1, ...cleanX.map((c) => r[c] as number)]);
  const result = computeOLSFromArrays(
    y,
    X,
    ['Intercepto', ...cleanX],
    yCol,
    cleanX,
    covariance,
    cleanX.length === 1 ? 'ols' : 'multiple_ols'
  );
  if (dropped > 0) {
    result.notes = [
      ...(result.notes ?? []),
      dropped === 1
        ? 'Se omitió 1 observación con valores faltantes (NA) en alguna variable del modelo.'
        : `Se omitieron ${dropped} observaciones con valores faltantes (NA) en alguna variable del modelo.`,
    ];
  }
  return result;
}

export function computeScatter(dataset: Dataset, xCol: string, yCol: string, title?: string): ScatterResult {
  const rows = dataset.rows.filter(
    (r) =>
      typeof r[xCol] === 'number' &&
      Number.isFinite(r[xCol]) &&
      typeof r[yCol] === 'number' &&
      Number.isFinite(r[yCol])
  );
  if (rows.length < 3) {
    throw new Error(`Se requieren al menos 3 pares válidos (${xCol}, ${yCol}) para dispersión.`);
  }
  const missing = dataset.rows.length - rows.length;
  const ols = computeOLS(dataset, yCol, [xCol], 'HC3');
  const mx = mean(rows.map((r) => r[xCol] as number));
  const my = mean(rows.map((r) => r[yCol] as number));
  const sx = std(rows.map((r) => r[xCol] as number), 1);
  const sy = std(rows.map((r) => r[yCol] as number), 1);
  let cov = 0;
  for (const r of rows) cov += ((r[xCol] as number) - mx) * ((r[yCol] as number) - my);
  cov /= rows.length - 1;
  return {
    xCol,
    yCol,
    title: title || `${yCol} vs ${xCol}`,
    points: rows.map((r) => ({ x: r[xCol] as number, y: r[yCol] as number })),
    intercept: ols.coefficients[0].estimate,
    slope: ols.coefficients[1].estimate,
    r2: ols.r2,
    corr: sx * sy > 0 ? cov / (sx * sy) : 0,
    n: rows.length,
    missing,
  };
}

export function computeTimePlot(
  dataset: Dataset,
  timeCol: string,
  valueCol: string,
  opts: { title?: string; xLabel?: string; yLabel?: string; color?: string; showLegend?: boolean } = {}
): TimePlotResult {
  const pairs = dataset.rows
    .map((r, i) => {
      const tRaw = r[timeCol];
      const y = r[valueCol];
      if (typeof y !== 'number' || !Number.isFinite(y)) return null;
      const x = typeof tRaw === 'number' && Number.isFinite(tRaw) ? tRaw : i + 1;
      return { label: String(tRaw ?? i + 1), x, y };
    })
    .filter((p): p is { label: string; x: number; y: number } => p !== null)
    .sort((a, b) => a.x - b.x);
  if (pairs.length < 2) {
    throw new Error(`La serie temporal "${valueCol}" necesita al menos 2 observaciones válidas.`);
  }
  return {
    timeCol,
    valueCol,
    title: opts.title || `Serie temporal: ${valueCol}`,
    xLabel: opts.xLabel || timeCol,
    yLabel: opts.yLabel || valueCol,
    color: opts.color || '#6cc9ac',
    showLegend: opts.showLegend !== false,
    series: pairs,
    n: pairs.length,
    missing: dataset.rows.length - pairs.length,
  };
}

// Huber IRLS robust regression
export function computeHuberIRLS(
  dataset: Dataset,
  yCol: string,
  xCols: string[],
  delta = 1.345
): RegressionResult {
  const base = computeOLS(dataset, yCol, xCols, 'classic');
  const X = base.xMatrix!;
  const y = base.actual;
  const n = y.length;
  const k = base.k;
  let beta = base.coefficients.map((c) => c.estimate);

  for (let iter = 0; iter < 30; iter++) {
    const res = y.map((yi, i) => yi - X[i].reduce((acc, v, j) => acc + v * beta[j], 0));
    const absSorted = res.map((e) => Math.abs(e)).sort((a, b) => a - b);
    const mad = quantile(absSorted, 0.5) / 0.6745 || 1;
    const weights = res.map((e) => {
      const u = Math.abs(e) / (delta * mad);
      return u <= 1 ? 1 : 1 / u;
    });
    const XT_W_X: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    const XT_W_y: number[] = new Array(k).fill(0);
    for (let i = 0; i < n; i++) {
      const wi = weights[i];
      for (let a = 0; a < k; a++) {
        XT_W_y[a] += wi * X[i][a] * y[i];
        for (let b = 0; b < k; b++) {
          XT_W_X[a][b] += wi * X[i][a] * X[i][b];
        }
      }
    }
    const nextBeta = matVec(invertMatrix(XT_W_X), XT_W_y);
    const diff = Math.max(...nextBeta.map((v, j) => Math.abs(v - beta[j])));
    beta = nextBeta;
    if (diff < 1e-6) break;
  }

  const fitted = X.map((row) => row.reduce((acc, v, j) => acc + v * beta[j], 0));
  const residuals = y.map((yi, i) => yi - fitted[i]);
  const ssr = residuals.reduce((a, e) => a + e * e, 0);
  const yMean = mean(y);
  const sst = y.reduce((a, yi) => a + (yi - yMean) ** 2, 0);
  const s2 = ssr / (n - k);
  const XTXInv = invertMatrix(matmul(transpose(X), X));
  const tCrit = studentTCrit(0.05, n - k);

  const coefficients: CoefficientRow[] = base.coefficients.map((c, j) => {
    const se = Math.sqrt(Math.max(0, XTXInv[j][j] * s2));
    const tStat = se > 0 ? beta[j] / se : 0;
    return {
      term: c.term,
      estimate: beta[j],
      stdError: se,
      tStat,
      pValue: studentTPValue(tStat, n - k),
      ciLow: beta[j] - tCrit * se,
      ciHigh: beta[j] + tCrit * se,
    };
  });

  return {
    ...base,
    kind: 'robust',
    covariance: `Huber IRLS (δ=${delta})`,
    coefficients,
    fitted,
    residuals,
    ssr,
    rmse: Math.sqrt(ssr / n),
    r2: sst > 0 ? 1 - ssr / sst : 0,
    adjR2: sst > 0 ? 1 - (ssr / (n - k)) / (sst / (n - 1)) : 0,
    formulaFitted: buildFormulaFitted(yCol, coefficients),
    notes: ['Los coeficientes reducen el peso de valores atípicos mediante pérdida de Huber.'],
  };
}

// Binary Logistic Regression via Newton-Raphson
export function computeLogit(dataset: Dataset, yCol: string, xCols: string[]): RegressionResult {
  const cleanX = xCols.filter((c) => c && c !== yCol);
  if (!cleanX.length) throw new Error('Selecciona al menos una variable explicativa.');
  const rows = dataset.rows.filter(
    (r) =>
      typeof r[yCol] === 'number' &&
      (r[yCol] === 0 || r[yCol] === 1) &&
      cleanX.every((c) => typeof r[c] === 'number' && Number.isFinite(r[c]))
  );
  if (rows.length < cleanX.length + 10) {
    throw new Error(`Logit requiere una variable binaria (0/1) con al menos ${cleanX.length + 10} filas válidas.`);
  }
  const n = rows.length;
  const k = cleanX.length + 1;
  const y = rows.map((r) => r[yCol] as number);
  const X = rows.map((r) => [1, ...cleanX.map((c) => r[c] as number)]);
  let beta = new Array(k).fill(0);

  const sigmoid = (z: number) => {
    if (z > 30) return 1 - 1e-12;
    if (z < -30) return 1e-12;
    return 1 / (1 + Math.exp(-z));
  };

  let infoInv: number[][] = [];
  for (let iter = 0; iter < 30; iter++) {
    const grad = new Array(k).fill(0);
    const H: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let i = 0; i < n; i++) {
      const eta = X[i].reduce((a, v, j) => a + v * beta[j], 0);
      const p = sigmoid(eta);
      const w = Math.max(1e-8, p * (1 - p));
      const diff = y[i] - p;
      for (let a = 0; a < k; a++) {
        grad[a] += X[i][a] * diff;
        for (let b = 0; b < k; b++) {
          H[a][b] += w * X[i][a] * X[i][b];
        }
      }
    }
    infoInv = invertMatrix(H);
    const step = matVec(infoInv, grad);
    const maxStep = Math.max(...step.map(Math.abs));
    beta = beta.map((v, j) => v + step[j]);
    if (maxStep < 1e-6) break;
  }

  const probs = X.map((r) => sigmoid(r.reduce((a, v, j) => a + v * beta[j], 0)));
  const ll = y.reduce(
    (acc, yi, i) => acc + yi * Math.log(Math.max(1e-12, probs[i])) + (1 - yi) * Math.log(Math.max(1e-12, 1 - probs[i])),
    0
  );
  const pBar = mean(y);
  const llNull = y.reduce(
    (acc, yi) => acc + yi * Math.log(Math.max(1e-12, pBar)) + (1 - yi) * Math.log(Math.max(1e-12, 1 - pBar)),
    0
  );
  const pseudoR2 = llNull !== 0 ? 1 - ll / llNull : 0;
  const correct = y.reduce((acc, yi, i) => acc + ((probs[i] >= 0.5 ? 1 : 0) === yi ? 1 : 0), 0);
  const residuals = y.map((yi, i) => yi - probs[i]);
  const termNames = ['Intercepto', ...cleanX];
  const coefficients: CoefficientRow[] = termNames.map((term, j) => {
    const se = Math.sqrt(Math.max(0, infoInv[j][j]));
    const z = se > 0 ? beta[j] / se : 0;
    const pVal = 2 * (1 - normalCdf(Math.abs(z)));
    return {
      term,
      estimate: beta[j],
      stdError: se,
      tStat: z,
      pValue: pVal,
      ciLow: beta[j] - 1.96 * se,
      ciHigh: beta[j] + 1.96 * se,
    };
  });

  return {
    kind: 'logit',
    yCol,
    xCols: cleanX,
    covariance: 'MLE (Fisher)',
    n,
    k,
    dfResid: n - k,
    coefficients,
    r2: pseudoR2,
    adjR2: pseudoR2,
    fStat: null,
    fPValue: null,
    rmse: Math.sqrt(mean(residuals.map((e) => e * e))),
    ssr: residuals.reduce((a, e) => a + e * e, 0),
    sst: y.reduce((a, yi) => a + (yi - pBar) ** 2, 0),
    aic: 2 * k - 2 * ll,
    bic: k * Math.log(n) - 2 * ll,
    durbinWatson: null,
    logLik: ll,
    accuracy: correct / n,
    residuals,
    fitted: probs,
    actual: y,
    formulaPopulation: `logit(P(${yCol}=1)) = β₀ + ${cleanX.map((c, i) => `β${subscript(i + 1)}·${c}`).join(' + ')}`,
    formulaFitted: buildFormulaFitted(`logit(${yCol})`, coefficients),
    notes: [`Pseudo R² de McFadden: ${pseudoR2.toFixed(4)} · Exactitud: ${((correct / n) * 100).toFixed(1)}%`],
  };
}

// Two-Stage Least Squares (IV / 2SLS)
export function computeIV2SLS(
  dataset: Dataset,
  yCol: string,
  endogenous: string,
  instrument: string,
  controls: string[]
): RegressionResult {
  const cleanControls = controls.filter((c) => c && c !== yCol && c !== endogenous && c !== instrument);
  const allCols = [yCol, endogenous, instrument, ...cleanControls];
  const rows = dataset.rows.filter((r) =>
    allCols.every((c) => typeof r[c] === 'number' && Number.isFinite(r[c]))
  );
  if (rows.length < allCols.length + 6) {
    throw new Error('Muestra insuficiente para estimar 2SLS.');
  }
  const n = rows.length;
  const y = rows.map((r) => r[yCol] as number);
  const endog = rows.map((r) => r[endogenous] as number);
  const Z = rows.map((r) => [1, r[instrument] as number, ...cleanControls.map((c) => r[c] as number)]);

  // Stage 1: endogenous ~ instrument + controls
  const stage1 = computeOLSFromArrays(
    endog,
    Z,
    ['Intercepto', instrument, ...cleanControls],
    endogenous,
    [instrument, ...cleanControls],
    'classic',
    'multiple_ols'
  );
  const endogHat = stage1.fitted;
  const instT = stage1.coefficients[1].tStat;
  const firstStageF = instT * instT;

  // Stage 2: y ~ endogHat + controls
  const XHat = rows.map((r, i) => [1, endogHat[i], ...cleanControls.map((c) => r[c] as number)]);
  const XActual = rows.map((r) => [1, r[endogenous] as number, ...cleanControls.map((c) => r[c] as number)]);
  const stage2 = computeOLSFromArrays(
    y,
    XHat,
    ['Intercepto', endogenous, ...cleanControls],
    yCol,
    [endogenous, ...cleanControls],
    'classic',
    'multiple_ols'
  );
  const beta = stage2.coefficients.map((c) => c.estimate);
  // True residuals use actual X (not XHat)
  const trueFitted = XActual.map((r) => r.reduce((a, v, j) => a + v * beta[j], 0));
  const trueResiduals = y.map((yi, i) => yi - trueFitted[i]);
  const ssr = trueResiduals.reduce((a, e) => a + e * e, 0);
  const yMean = mean(y);
  const sst = y.reduce((a, yi) => a + (yi - yMean) ** 2, 0);
  const k = beta.length;
  const s2 = ssr / (n - k);
  const XHatTXHatInv = invertMatrix(matmul(transpose(XHat), XHat));
  const tCrit = studentTCrit(0.05, n - k);

  const coefficients: CoefficientRow[] = stage2.coefficients.map((c, j) => {
    const se = Math.sqrt(Math.max(0, XHatTXHatInv[j][j] * s2));
    const tStat = se > 0 ? beta[j] / se : 0;
    return {
      term: c.term,
      estimate: beta[j],
      stdError: se,
      tStat,
      pValue: studentTPValue(tStat, n - k),
      ciLow: beta[j] - tCrit * se,
      ciHigh: beta[j] + tCrit * se,
    };
  });

  return {
    ...stage2,
    kind: 'iv2sls',
    covariance: '2SLS (IV)',
    coefficients,
    fitted: trueFitted,
    residuals: trueResiduals,
    ssr,
    rmse: Math.sqrt(ssr / n),
    r2: sst > 0 ? 1 - ssr / sst : 0,
    adjR2: sst > 0 ? 1 - (ssr / (n - k)) / (sst / (n - 1)) : 0,
    firstStageF,
    endogenousCol: endogenous,
    instrumentCols: [instrument],
    formulaFitted: buildFormulaFitted(yCol, coefficients),
    notes: [
      `Instrumento de "${endogenous}": ${instrument}.`,
      `Estadístico F de primera etapa: ${firstStageF.toFixed(2)} ${firstStageF < 10 ? '(posible instrumento débil < 10)' : '(instrumento fuerte ≥ 10)'}.`,
    ],
  };
}

// Diagnostics for fitted model
export function computeDiagnostics(model: RegressionResult, label: string): DiagnosticsResult {
  const n = model.n;
  const res = model.residuals;
  const resMean = mean(res);
  const resStd = std(res, 1);
  const sk = skewness(res);
  const kurt = excessKurtosis(res);
  const jb = (n / 6) * (sk * sk + (kurt * kurt) / 4);
  const jbP = chi2PValue(jb, 2);

  // Breusch-Pagan test: regress e^2 on X
  let bpLM: number | null = null;
  let bpP: number | null = null;
  if (model.xMatrix && model.k >= 2 && model.kind !== 'logit') {
    const e2 = res.map((e) => e * e);
    try {
      const aux = computeOLSFromArrays(
        e2,
        model.xMatrix,
        model.coefficients.map((c) => c.term),
        'e²',
        model.xCols,
        'classic',
        'multiple_ols'
      );
      bpLM = n * Math.max(0, aux.r2);
      bpP = chi2PValue(bpLM, model.k - 1);
    } catch {
      bpLM = null;
      bpP = null;
    }
  }

  const vifs = model.coefficients
    .filter((c) => typeof c.vif === 'number' && Number.isFinite(c.vif))
    .map((c) => ({ term: c.term, vif: c.vif as number }));
  const maxVIF = vifs.length ? Math.max(...vifs.map((v) => v.vif)) : null;
  const maxLeverage = model.leverage?.length ? Math.max(...model.leverage) : null;

  const flags: DiagnosticsResult['flags'] = [];
  if (bpP !== null) {
    if (bpP < 0.05) {
      flags.push({
        severity: 'warn',
        title: 'Posible heterocedasticidad',
        detail: `Breusch–Pagan LM = ${bpLM!.toFixed(2)} (p = ${bpP.toFixed(4)} < 0.05). Conviene usar errores estándar HC3.`,
      });
    } else {
      flags.push({
        severity: 'ok',
        title: 'Homocedasticidad no rechazada',
        detail: `Breusch–Pagan LM = ${bpLM!.toFixed(2)} (p = ${bpP.toFixed(4)}).`,
      });
    }
  }
  if (jbP < 0.05) {
    flags.push({
      severity: 'warn',
      title: 'Residuos no normales al 5%',
      detail: `Jarque–Bera = ${jb.toFixed(2)} (p = ${jbP.toFixed(4)}). Revisa colas pesadas o atípicos en el gráfico Q–Q.`,
    });
  } else {
    flags.push({
      severity: 'ok',
      title: 'Normalidad residual no rechazada',
      detail: `Jarque–Bera = ${jb.toFixed(2)} (p = ${jbP.toFixed(4)}).`,
    });
  }
  if (maxVIF !== null) {
    if (maxVIF >= 10) {
      flags.push({
        severity: 'alert',
        title: 'Multicolinealidad elevada',
        detail: `VIF máximo = ${maxVIF.toFixed(2)} (≥ 10). Los errores estándar pueden estar inflados.`,
      });
    } else if (maxVIF >= 5) {
      flags.push({
        severity: 'warn',
        title: 'Multicolinealidad moderada',
        detail: `VIF máximo = ${maxVIF.toFixed(2)}.`,
      });
    } else {
      flags.push({
        severity: 'ok',
        title: 'Sin colinealidad severa',
        detail: `VIF máximo = ${maxVIF.toFixed(2)}.`,
      });
    }
  }
  if (model.durbinWatson !== null) {
    const dw = model.durbinWatson;
    if (dw < 1.5 || dw > 2.5) {
      flags.push({
        severity: 'warn',
        title: 'Posible autocorrelación residual',
        detail: `Durbin–Watson = ${dw.toFixed(3)} (lejos de 2.0).`,
      });
    } else {
      flags.push({
        severity: 'ok',
        title: 'Durbin–Watson cercano a 2',
        detail: `DW = ${dw.toFixed(3)}.`,
      });
    }
  }

  return {
    modelLabel: label,
    n,
    breuschPaganLM: bpLM,
    breuschPaganP: bpP,
    durbinWatson: model.durbinWatson,
    jarqueBera: jb,
    jarqueBeraP: jbP,
    residualMean: resMean,
    residualStd: resStd,
    maxVIF,
    vifs,
    maxLeverage,
    flags,
  };
}

// PCA on standardized variables
export function computePCA(dataset: Dataset, columns: string[]): PCAResult {
  const cols = columns.length ? columns.filter((c) => dataset.numericColumns.includes(c)) : dataset.numericColumns;
  if (cols.length < 2) throw new Error('PCA requiere al menos 2 variables numéricas.');
  const corr = computeCorrelationOrCovariance(dataset, cols, 'correlation');
  const { values, vectors } = jacobiEigen(corr.values);
  const total = values.reduce((a, v) => a + Math.max(0, v), 0) || 1;
  let cum = 0;
  return {
    columns: cols,
    n: corr.n,
    components: values.map((eig, idx) => {
      const ratio = Math.max(0, eig) / total;
      cum += ratio;
      return {
        name: `PC${idx + 1}`,
        eigenvalue: Math.max(0, eig),
        varianceRatio: ratio,
        cumulativeRatio: Math.min(1, cum),
        loadings: vectors[idx],
      };
    }),
  };
}

// K-Means clustering
export function computeKMeans(dataset: Dataset, xCol: string, yCol: string, kRaw = 3): KMeansResult {
  const k = Math.max(2, Math.min(6, Math.round(kRaw)));
  const rows = dataset.rows.filter(
    (r) =>
      typeof r[xCol] === 'number' &&
      Number.isFinite(r[xCol]) &&
      typeof r[yCol] === 'number' &&
      Number.isFinite(r[yCol])
  );
  if (rows.length < k * 3) {
    throw new Error(`Se necesitan al menos ${k * 3} observaciones para k=${k} grupos.`);
  }
  const pts = rows.map((r) => [r[xCol] as number, r[yCol] as number]);
  const mx = mean(pts.map((p) => p[0]));
  const my = mean(pts.map((p) => p[1]));
  const sx = std(pts.map((p) => p[0]), 1) || 1;
  const sy = std(pts.map((p) => p[1]), 1) || 1;
  const z = pts.map((p) => [(p[0] - mx) / sx, (p[1] - my) / sy]);

  // Deterministic initialization evenly spaced along first sorted coordinate
  const sortedIdx = z
    .map((p, i) => ({ v: p[0] + p[1], i }))
    .sort((a, b) => a.v - b.v)
    .map((o) => o.i);
  let centers = Array.from({ length: k }, (_, c) => {
    const idx = sortedIdx[Math.floor(((c + 0.5) / k) * z.length)];
    return [...z[idx]];
  });
  let labels = new Array(z.length).fill(0);

  for (let iter = 0; iter < 40; iter++) {
    let changed = false;
    for (let i = 0; i < z.length; i++) {
      let best = 0;
      let bestDist = Infinity;
      for (let c = 0; c < k; c++) {
        const d = (z[i][0] - centers[c][0]) ** 2 + (z[i][1] - centers[c][1]) ** 2;
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      if (labels[i] !== best) {
        labels[i] = best;
        changed = true;
      }
    }
    const nextCenters = Array.from({ length: k }, () => [0, 0]);
    const counts = new Array(k).fill(0);
    for (let i = 0; i < z.length; i++) {
      nextCenters[labels[i]][0] += z[i][0];
      nextCenters[labels[i]][1] += z[i][1];
      counts[labels[i]]++;
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) {
        centers[c] = [nextCenters[c][0] / counts[c], nextCenters[c][1] / counts[c]];
      }
    }
    if (!changed) break;
  }

  const counts = new Array(k).fill(0);
  let inertia = 0;
  for (let i = 0; i < z.length; i++) {
    const c = labels[i];
    counts[c]++;
    inertia += (z[i][0] - centers[c][0]) ** 2 + (z[i][1] - centers[c][1]) ** 2;
  }

  // Silhouette score
  let silSum = 0;
  for (let i = 0; i < z.length; i++) {
    const ci = labels[i];
    let aSum = 0;
    let aCount = 0;
    const bSums = new Array(k).fill(0);
    const bCounts = new Array(k).fill(0);
    for (let j = 0; j < z.length; j++) {
      if (i === j) continue;
      const d = Math.hypot(z[i][0] - z[j][0], z[i][1] - z[j][1]);
      if (labels[j] === ci) {
        aSum += d;
        aCount++;
      } else {
        bSums[labels[j]] += d;
        bCounts[labels[j]]++;
      }
    }
    const a = aCount > 0 ? aSum / aCount : 0;
    let b = Infinity;
    for (let c = 0; c < k; c++) {
      if (c !== ci && bCounts[c] > 0) b = Math.min(b, bSums[c] / bCounts[c]);
    }
    const denom = Math.max(a, b);
    silSum += denom > 0 && Number.isFinite(denom) ? (b - a) / denom : 0;
  }

  return {
    k,
    xCol,
    yCol,
    columns: [xCol, yCol],
    n: pts.length,
    silhouette: silSum / pts.length,
    inertia,
    centers: centers.map((c) => [c[0] * sx + mx, c[1] * sy + my]),
    counts,
    points: pts.map((p, i) => ({ x: p[0], y: p[1], cluster: labels[i] })),
  };
}

// AR(p) model + forecast
export function computeARp(dataset: Dataset, column: string, pRaw = 1, horizonRaw = 6): ARIMAResult {
  const vals = getNumericValues(dataset.rows, column);
  const p = Math.max(1, Math.min(4, Math.round(pRaw)));
  const horizon = Math.max(1, Math.min(20, Math.round(horizonRaw)));
  if (vals.length < p + 8) {
    throw new Error(`Se necesitan al menos ${p + 8} observaciones para ajustar AR(${p}).`);
  }
  const y: number[] = [];
  const X: number[][] = [];
  for (let t = p; t < vals.length; t++) {
    y.push(vals[t]);
    const row = [1];
    for (let lag = 1; lag <= p; lag++) row.push(vals[t - lag]);
    X.push(row);
  }
  const ols = computeOLSFromArrays(
    y,
    X,
    ['Intercepto', ...Array.from({ length: p }, (_, i) => `φ${subscript(i + 1)}`)],
    column,
    Array.from({ length: p }, (_, i) => `${column}_t-${i + 1}`),
    'classic',
    'multiple_ols'
  );
  const intercept = ols.coefficients[0].estimate;
  const phi = ols.coefficients.slice(1).map((c) => c.estimate);
  const sigma = Math.sqrt(ols.ssr / ols.dfResid);
  const history = [...vals];
  const forecast: ARIMAResult['forecast'] = [];
  for (let h = 1; h <= horizon; h++) {
    let pred = intercept;
    for (let lag = 1; lag <= p; lag++) {
      pred += phi[lag - 1] * history[history.length - lag];
    }
    history.push(pred);
    const se = sigma * Math.sqrt(h);
    forecast.push({ step: h, value: pred, low95: pred - 1.96 * se, high95: pred + 1.96 * se });
  }
  const sumAbsPhi = phi.reduce((a, v) => a + Math.abs(v), 0);
  return {
    column,
    p,
    horizon,
    n: vals.length,
    intercept,
    phi,
    sigma,
    aic: ols.aic,
    bic: ols.bic,
    fitted: ols.fitted,
    actual: y,
    forecast,
    isStationary: sumAbsPhi < 1,
  };
}

export function computeACF(dataset: Dataset, column: string, maxLagRaw = 12): ACFResult {
  const vals = getNumericValues(dataset.rows, column);
  const n = vals.length;
  if (n < 8) throw new Error('Se requieren al menos 8 observaciones para calcular ACF.');
  const maxLag = Math.min(Math.floor(n / 2), Math.max(4, Math.round(maxLagRaw)));
  const m = mean(vals);
  const den = vals.reduce((a, v) => a + (v - m) ** 2, 0) || 1;
  const ci = 1.96 / Math.sqrt(n);
  const lags = Array.from({ length: maxLag }, (_, idx) => {
    const lag = idx + 1;
    let num = 0;
    for (let t = lag; t < n; t++) num += (vals[t] - m) * (vals[t - lag] - m);
    return { lag, value: num / den, ci };
  });
  return { column, n, maxLag, lags };
}

export function computeKPSS(values: number[]) {
  const n = values.length;
  const m = mean(values);
  const e = values.map((v) => v - m);
  let partial = 0;
  let sumS2 = 0;
  let gamma0 = 0;
  for (let t = 0; t < n; t++) {
    partial += e[t];
    sumS2 += partial * partial;
    gamma0 += e[t] * e[t];
  }
  gamma0 /= n;
  const lags = Math.max(0, Math.min(Math.floor(n / 4), Math.floor(4 * Math.pow(n / 100, 2 / 9))));
  let longRunVar = gamma0;
  for (let l = 1; l <= lags; l++) {
    const w = 1 - l / (lags + 1); // Bartlett kernel
    let cov = 0;
    for (let t = l; t < n; t++) {
      cov += e[t] * e[t - l];
    }
    longRunVar += 2 * w * (cov / n);
  }
  const stat = longRunVar > 1e-12 ? sumS2 / (n * n * longRunVar) : 0;
  const critical10pct = 0.347;
  const critical5pct = 0.463;
  const critical2_5pct = 0.574;
  const critical1pct = 0.739;
  const stationary5pct = stat < critical5pct;
  const pValueApprox =
    stat >= critical1pct
      ? 0.008
      : stat >= critical2_5pct
        ? 0.025
        : stat >= critical5pct
          ? 0.04
          : stat >= critical10pct
            ? 0.075
            : 0.12;
  return {
    stat,
    critical10pct,
    critical5pct,
    critical2_5pct,
    critical1pct,
    pValueApprox,
    lags,
    stationary5pct,
  };
}

export function computeADF(dataset: Dataset, column: string): ADFResult {
  const vals = getNumericValues(dataset.rows, column);
  if (vals.length < 12) throw new Error('Se requieren al menos 12 observaciones para ADF/KPSS.');
  const y: number[] = [];
  const X: number[][] = [];
  for (let t = 1; t < vals.length; t++) {
    y.push(vals[t] - vals[t - 1]);
    X.push([1, vals[t - 1]]);
  }
  const ols = computeOLSFromArrays(y, X, ['Intercepto', 'y_t-1'], `Δ${column}`, [`${column}_t-1`], 'classic', 'ols');
  const gamma = ols.coefficients[1].estimate;
  const tau = ols.coefficients[1].tStat;
  const critical5pct = -2.89;
  const stationary5pct = tau < critical5pct;
  // Rough MacKinnon approximation for constant, no trend
  const pApprox = tau < -3.5 ? 0.008 : tau < -2.89 ? 0.035 : tau < -2.58 ? 0.08 : tau < -1.95 ? 0.3 : 0.65;
  const kpss = computeKPSS(vals);
  let jointDiagnosis = '';
  if (stationary5pct && kpss.stationary5pct) {
    jointDiagnosis = 'Estacionaria confirmada (ADF rechaza raíz unitaria y KPSS no rechaza estacionariedad).';
  } else if (!stationary5pct && !kpss.stationary5pct) {
    jointDiagnosis = 'No estacionaria confirmada (raíz unitaria): aplica diferenciación o rendimientos logarítmicos.';
  } else if (stationary5pct && !kpss.stationary5pct) {
    jointDiagnosis = 'Estacionaria en tendencia o posible quiebre estructural (ADF y KPSS discrepan).';
  } else {
    jointDiagnosis = 'Evidencia inconclusa (baja potencia muestral): revisa correlograma ACF o amplía la muestra.';
  }
  return {
    column,
    n: vals.length,
    tauStat: tau,
    pValueApprox: pApprox,
    gamma,
    critical5pct,
    stationary5pct,
    kpss,
    jointDiagnosis,
  };
}

export function computeMeanCI(dataset: Dataset, column: string, level = 0.95): MeanCIResult {
  const vals = getNumericValues(dataset.rows, column);
  if (vals.length < 3) throw new Error('Se requieren al menos 3 valores numéricos.');
  const n = vals.length;
  const m = mean(vals);
  const se = std(vals, 1) / Math.sqrt(n);
  const tCrit = studentTCrit(1 - level, n - 1);
  return {
    column,
    n,
    mean: m,
    stdError: se,
    level,
    tCrit,
    low: m - tCrit * se,
    high: m + tCrit * se,
  };
}

export function computePairedTest(dataset: Dataset, colA: string, colB: string): PairedTestResult {
  const diffs: number[] = [];
  for (const r of dataset.rows) {
    const a = r[colA];
    const b = r[colB];
    if (typeof a === 'number' && Number.isFinite(a) && typeof b === 'number' && Number.isFinite(b)) {
      diffs.push(a - b);
    }
  }
  if (diffs.length < 3) throw new Error('Se requieren al menos 3 pares válidos.');
  const n = diffs.length;
  const md = mean(diffs);
  const sd = std(diffs, 1);
  const se = sd / Math.sqrt(n);
  const tStat = se > 0 ? md / se : 0;
  const pValue = studentTPValue(tStat, n - 1);
  const tCrit = studentTCrit(0.05, n - 1);
  return {
    colA,
    colB,
    n,
    meanDiff: md,
    stdDiff: sd,
    tStat,
    pValue,
    ciLow: md - tCrit * se,
    ciHigh: md + tCrit * se,
  };
}

// Robust CSV/TSV parser supporting comma, semicolon, tab, and quoted fields
export function parseCSV(text: string, name = 'Datos CSV'): Dataset {
  const trimmed = text.trim();
  if (!trimmed) throw new Error('El contenido CSV/Excel está vacío.');
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) throw new Error('El archivo debe incluir encabezado y al menos una fila de datos.');
  const header = lines[0];
  const countUnquoted = (line: string, target: string): number => {
    let count = 0;
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') i += 1;
        else inQuotes = !inQuotes;
      } else if (!inQuotes && ch === target) {
        count += 1;
      }
    }
    return count;
  };
  const tabs = countUnquoted(header, '\t');
  const semis = countUnquoted(header, ';');
  const commas = countUnquoted(header, ',');
  const delim =
    tabs > 0 && tabs >= semis && tabs >= commas
      ? '\t'
      : semis > commas
        ? ';'
        : ',';

  const splitLine = (line: string): string[] => {
    const out: string[] = [];
    let cur = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === delim && !inQuotes) {
        out.push(cur.trim());
        cur = '';
      } else {
        cur += ch;
      }
    }
    out.push(cur.trim());
    return out;
  };

  const columns = splitLine(lines[0]).map((c, i) => c || `col_${i + 1}`);
  const rows: DataRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = splitLine(lines[i]);
    const row: DataRow = {};
    columns.forEach((col, j) => {
      const raw = cells[j] ?? '';
      if (raw === '' || raw.toLowerCase() === 'na' || raw.toLowerCase() === 'null') {
        row[col] = null;
      } else {
        const num = Number(raw);
        row[col] = Number.isFinite(num) ? num : raw;
      }
    });
    rows.push(row);
  }
  const numericColumns = columns.filter((col) => {
    const nums = getNumericValues(rows, col).length;
    return nums > 0 && nums >= rows.length * 0.5;
  });
  return { name, source: 'Archivo importado (CSV/Excel)', columns, numericColumns, rows };
}
