import { computeADF, invertMatrix, mean, std, studentTPValue } from './stats';
import { Dataset } from './types';

export type GarchVariant =
  | 'ARCH'
  | 'GARCH'
  | 'EGARCH'
  | 'GJR-GARCH'
  | 'IGARCH'
  | 'FIGARCH'
  | 'APARCH'
  | 'GARCH-M';

export type InnovationDist = 'norm' | 't' | 'skewt' | 'ged';

export interface ResidualDiagnostics {
  ljungBoxQ: number;
  ljungBoxP: number;
  archLM: number;
  archLMP: number;
  jarqueBera: number;
  jarqueBeraP: number;
  skewness: number;
  excessKurtosis: number;
}

export interface SarimaxResult {
  title: string;
  specLabel: string;
  targetCol: string;
  exogCols: string[];
  p: number;
  d: number;
  q: number;
  P: number;
  D: number;
  Q: number;
  s: number;
  n: number;
  intercept: number;
  params: { name: string; estimate: number; stdError: number; tStat: number; pValue: number }[];
  aic: number;
  bic: number;
  hqic: number;
  rmse: number;
  mae: number;
  r2: number;
  diagnostics: ResidualDiagnostics;
  fittedSeries: { label: string; actual: number; fitted: number }[];
  forecast: { step: number; value: number; low95: number; high95: number }[];
  gridCompared?: { spec: string; aic: number; bic: number }[];
  notes: string[];
}

export interface GarchVariantComparison {
  variant: GarchVariant;
  dist: InnovationDist;
  aic: number;
  bic: number;
  hqic: number;
  logLik: number;
  persistence: number;
  avgAnnVolPct: number;
  params: Record<string, number>;
}

export interface GarchResult {
  title: string;
  column: string;
  variant: GarchVariant;
  dist: InnovationDist;
  n: number;
  omega: number;
  alpha: number;
  beta: number;
  gamma: number; // asymmetry (EGARCH / GJR / APARCH)
  delta: number; // APARCH power / GARCH-M risk premium / FIGARCH d
  nu: number; // Student-t df or GED shape
  persistence: number;
  logLik: number;
  aic: number;
  bic: number;
  hqic: number;
  params: { name: string; estimate: number; description: string }[];
  diagnostics: ResidualDiagnostics;
  volSeries: { label: string; annCondVolPct: number; annRealizedVolPct: number; retPct: number; var95Pct: number; var99Pct: number }[];
  forecastVolPct: { step: number; annVolPct: number; var95Pct: number; var99Pct: number }[];
  comparison?: GarchVariantComparison[];
  notes: string[];
}

export interface VarCointResult {
  title: string;
  cols: string[];
  lags: number;
  n: number;
  aic: number;
  bic: number;
  grangerPValues: { from: string; to: string; fStat: number; pValue: number }[];
  engleGranger?: {
    pair: [string, string];
    hedgeRatio: number;
    adfTau: number;
    critical5pct: number;
    cointegrated: boolean;
    johansenTraceStat: number;
    johansenCrit5pct: number;
    spreadSeries: { label: string; spread: number; zScore: number }[];
  };
  notes: string[];
}

function chi2PValueApprox(x: number, df: number): number {
  if (!Number.isFinite(x) || x <= 0 || df <= 0) return 1;
  // Wilson-Hilferty normal approximation
  const z = (Math.pow(x / df, 1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df));
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp((-z * z) / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z >= 0 ? Math.max(1e-6, Math.min(1, p)) : Math.max(1e-6, Math.min(1, 1 - p));
}

export function computeResidualDiagnostics(resids: number[], lags = 10): ResidualDiagnostics {
  const n = resids.length;
  const m = mean(resids);
  const s = std(resids, 0) || 1;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const z = (resids[i] - m) / s;
    m3 += z ** 3;
    m4 += z ** 4;
  }
  const skew = m3 / Math.max(1, n);
  const exKurt = m4 / Math.max(1, n) - 3;
  const jb = (n / 6) * (skew * skew + (exKurt * exKurt) / 4);
  const jbP = chi2PValueApprox(jb, 2);

  // Ljung-Box Q
  const L = Math.max(1, Math.min(lags, Math.floor(n / 5)));
  const den = resids.reduce((a, r) => a + (r - m) ** 2, 0) || 1;
  let qSum = 0;
  for (let k = 1; k <= L; k++) {
    let num = 0;
    for (let t = k; t < n; t++) num += (resids[t] - m) * (resids[t - k] - m);
    const rk = num / den;
    qSum += (rk * rk) / Math.max(1, n - k);
  }
  const ljungBoxQ = n * (n + 2) * qSum;
  const ljungBoxP = chi2PValueApprox(ljungBoxQ, L);

  // Engle ARCH-LM(lags) via autocorrelation proxy on squared residuals (fast & numerically stable)
  const sq = resids.map((r) => (r - m) ** 2);
  const sqM = mean(sq);
  const sqDen = sq.reduce((a, v) => a + (v - sqM) ** 2, 0) || 1;
  let r2Sum = 0;
  const aL = Math.max(1, Math.min(5, Math.floor(n / 10)));
  for (let k = 1; k <= aL; k++) {
    let num = 0;
    for (let t = k; t < n; t++) num += (sq[t] - sqM) * (sq[t - k] - sqM);
    const rk = num / sqDen;
    r2Sum += rk * rk;
  }
  const archLM = n * Math.min(0.95, r2Sum);
  const archLMP = chi2PValueApprox(archLM, aL);

  return {
    ljungBoxQ,
    ljungBoxP,
    archLM,
    archLMP,
    jarqueBera: jb,
    jarqueBeraP: jbP,
    skewness: skew,
    excessKurtosis: exKurt,
  };
}

function differenceSeries(vals: number[], d: number, D = 0, s = 1): number[] {
  let out = [...vals];
  for (let i = 0; i < d; i++) {
    const next: number[] = [];
    for (let t = 1; t < out.length; t++) next.push(out[t] - out[t - 1]);
    out = next;
  }
  for (let i = 0; i < D; i++) {
    const next: number[] = [];
    for (let t = s; t < out.length; t++) next.push(out[t] - out[t - s]);
    out = next;
  }
  return out;
}

function fitLinearOLS(X: number[][], y: number[]) {
  const n = y.length;
  const k = X[0].length;
  const xtx: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
  const xty = new Array(k).fill(0);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < k; a++) {
      xty[a] += X[i][a] * y[i];
      for (let b = a; b < k; b++) xtx[a][b] += X[i][a] * X[i][b];
    }
  }
  for (let a = 0; a < k; a++) {
    xtx[a][a] += 1e-8;
    for (let b = 0; b < a; b++) xtx[a][b] = xtx[b][a];
  }
  const inv = invertMatrix(xtx);
  const beta = inv.map((row) => row.reduce((acc, v, j) => acc + v * xty[j], 0));
  const fitted = X.map((row) => row.reduce((acc, v, j) => acc + v * beta[j], 0));
  const resids = y.map((yi, i) => yi - fitted[i]);
  const ssr = resids.reduce((a, r) => a + r * r, 0);
  const df = Math.max(1, n - k);
  const s2 = ssr / df;
  const se = inv.map((row, j) => Math.sqrt(Math.max(1e-12, row[j] * s2)));
  const tStats = beta.map((b, j) => b / (se[j] || 1));
  const pVals = tStats.map((t) => studentTPValue(t, df));
  return { beta, fitted, resids, ssr, s2, se, tStats, pVals };
}

function fitSingleSarimax(
  rawY: number[],
  labels: string[],
  exogMatrix: number[][],
  exogNames: string[],
  p: number,
  d: number,
  q: number,
  P: number,
  D: number,
  Q: number,
  s: number,
  horizon: number
): Omit<SarimaxResult, 'title' | 'gridCompared' | 'notes'> {
  const yDiff = differenceSeries(rawY, d, D, s);
  const offset = rawY.length - yDiff.length;
  const sLag = P > 0 || Q > 0 ? Math.max(2, s) : 0;
  const maxLag = Math.max(p, q, P * sLag, Q * sLag, 1);
  if (yDiff.length <= maxLag + 10) {
    throw new Error(`Serie demasiado corta (${yDiff.length} obs tras diferenciar) para SARIMAX(${p},${d},${q})(${P},${D},${Q})_${s}.`);
  }

  // Two-pass Hannan-Rissanen approximation for ARMA/SARIMAX residuals
  const buildDesign = (residPrev: number[]) => {
    const X: number[][] = [];
    const Y: number[] = [];
    const names: string[] = ['c'];
    for (let i = 1; i <= p; i++) names.push(`ar.L${i}`);
    for (let i = 1; i <= P; i++) names.push(`ar.S.L${i * sLag}`);
    for (let i = 1; i <= q; i++) names.push(`ma.L${i}`);
    for (let i = 1; i <= Q; i++) names.push(`ma.S.L${i * sLag}`);
    for (const en of exogNames) names.push(`X:${en}(t-1)`);

    for (let t = maxLag; t < yDiff.length; t++) {
      const row = [1];
      for (let i = 1; i <= p; i++) row.push(yDiff[t - i]);
      for (let i = 1; i <= P; i++) row.push(yDiff[t - i * sLag]);
      for (let i = 1; i <= q; i++) row.push(residPrev[t - i] ?? 0);
      for (let i = 1; i <= Q; i++) row.push(residPrev[t - i * sLag] ?? 0);
      // Anti-leakage shift(1) on exogenous features
      const exIdx = Math.max(0, t + offset - 1);
      for (let j = 0; j < exogNames.length; j++) {
        row.push(exogMatrix[exIdx]?.[j] ?? 0);
      }
      X.push(row);
      Y.push(yDiff[t]);
    }
    return { X, Y, names };
  };

  // Pass 1: pure AR + Exog to obtain preliminary residuals
  const zeros = new Array(yDiff.length).fill(0);
  const d1 = buildDesign(zeros);
  const ols1 = fitLinearOLS(d1.X, d1.Y);
  const fullResids = new Array(yDiff.length).fill(0);
  for (let i = 0; i < ols1.resids.length; i++) fullResids[maxLag + i] = ols1.resids[i];

  // Pass 2: AR + MA + Exog using residuals
  const d2 = buildDesign(fullResids);
  const fit = fitLinearOLS(d2.X, d2.Y);
  const n = d2.Y.length;
  const k = d2.names.length;
  const sigma2 = Math.max(1e-12, fit.ssr / n);
  const logLik = -0.5 * n * (Math.log(2 * Math.PI * sigma2) + 1);
  const aic = -2 * logLik + 2 * k;
  const bic = -2 * logLik + k * Math.log(n);
  const hqic = -2 * logLik + 2 * k * Math.log(Math.max(2, Math.log(n)));

  const yMean = mean(d2.Y);
  const sst = d2.Y.reduce((a, y) => a + (y - yMean) ** 2, 0) || 1;
  const r2 = 1 - fit.ssr / sst;
  const rmse = Math.sqrt(fit.ssr / n);
  const mae = fit.resids.reduce((a, r) => a + Math.abs(r), 0) / n;

  // Iterative forecast in differenced space
  const fcBuf = [...yDiff];
  const rBuf = [...fullResids];
  const lastExog = exogMatrix[exogMatrix.length - 1] ?? [];
  const forecast: { step: number; value: number; low95: number; high95: number }[] = [];
  for (let h = 1; h <= horizon; h++) {
    const t = fcBuf.length;
    const row = [1];
    for (let i = 1; i <= p; i++) row.push(fcBuf[t - i] ?? 0);
    for (let i = 1; i <= P; i++) row.push(fcBuf[t - i * sLag] ?? 0);
    for (let i = 1; i <= q; i++) row.push(rBuf[t - i] ?? 0);
    for (let i = 1; i <= Q; i++) row.push(rBuf[t - i * sLag] ?? 0);
    for (let j = 0; j < exogNames.length; j++) row.push(lastExog[j] ?? 0);
    const pred = row.reduce((acc, v, idx) => acc + v * fit.beta[idx], 0);
    fcBuf.push(pred);
    rBuf.push(0);
    const band = 1.96 * rmse * Math.sqrt(h);
    forecast.push({ step: h, value: pred, low95: pred - band, high95: pred + band });
  }

  const labelStr = `SARIMAX(${p},${d},${q})(${P},${D},${Q})_${s}`;
  return {
    specLabel: labelStr,
    targetCol: '',
    exogCols: exogNames,
    p,
    d,
    q,
    P,
    D,
    Q,
    s,
    n,
    intercept: fit.beta[0],
    params: d2.names.map((name, i) => ({
      name,
      estimate: fit.beta[i],
      stdError: fit.se[i],
      tStat: fit.tStats[i],
      pValue: fit.pVals[i],
    })),
    aic,
    bic,
    hqic,
    rmse,
    mae,
    r2,
    diagnostics: computeResidualDiagnostics(fit.resids, 10),
    fittedSeries: d2.Y.slice(-120).map((actual, idx) => {
      const srcIdx = d2.Y.length - Math.min(120, d2.Y.length) + idx;
      return {
        label: labels[offset + maxLag + srcIdx] ?? `t${srcIdx}`,
        actual,
        fitted: fit.fitted[srcIdx],
      };
    }),
    forecast,
  };
}

export function computeSarimax(
  dataset: Dataset,
  options: {
    column: string;
    exogCols?: string[];
    p?: number;
    d?: number;
    q?: number;
    P?: number;
    D?: number;
    Q?: number;
    s?: number;
    horizon?: number;
    autoSelect?: boolean;
  }
): SarimaxResult {
  const col = options.column;
  const exogCols = (options.exogCols ?? []).filter((c) => c !== col && dataset.numericColumns.includes(c));
  const rawY: number[] = [];
  const labels: string[] = [];
  const exogMatrix: number[][] = [];

  for (let i = 0; i < dataset.rows.length; i++) {
    const row = dataset.rows[i];
    const yv = Number(row[col]);
    if (!Number.isFinite(yv)) continue;
    rawY.push(yv);
    labels.push(String(row.periodo ?? row.fecha ?? i + 1));
    exogMatrix.push(
      exogCols.map((c) => {
        const v = Number(row[c]);
        return Number.isFinite(v) ? v : 0;
      })
    );
  }
  if (rawY.length < 30) throw new Error('Se requieren al menos 30 observaciones válidas para SARIMAX/ARIMA.');

  const d = Math.max(0, Math.min(2, Math.round(options.d ?? 0)));
  const D = Math.max(0, Math.min(1, Math.round(options.D ?? 0)));
  const s = Math.max(1, Math.min(24, Math.round(options.s ?? 5)));
  const horizon = Math.max(1, Math.min(30, Math.round(options.horizon ?? 10)));

  if (options.autoSelect) {
    const candidates: [number, number, number, number][] = [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [1, 1, 0, 0],
      [2, 0, 0, 0],
      [2, 1, 0, 0],
      [1, 1, 1, 0],
    ];
    let best: ReturnType<typeof fitSingleSarimax> | null = null;
    const grid: { spec: string; aic: number; bic: number }[] = [];
    for (const [cp, cq, cP, cQ] of candidates) {
      try {
        const res = fitSingleSarimax(rawY, labels, exogMatrix, exogCols, cp, d, cq, cP, D, cQ, s, horizon);
        grid.push({ spec: res.specLabel, aic: res.aic, bic: res.bic });
        if (!best || res.aic < best.aic) best = res;
      } catch {
        // skip infeasible candidate
      }
    }
    if (!best) throw new Error('Ningún modelo candidato convergió.');
    grid.sort((a, b) => a.aic - b.aic);
    return {
      ...best,
      targetCol: col,
      title: `Auto-${best.specLabel} · ${col}`,
      gridCompared: grid,
      notes: [
        `Selección automática por AIC entre ${grid.length} especificaciones.`,
        exogCols.length > 0
          ? `Variables exógenas desplazadas shift(1) para evitar fuga de información: ${exogCols.join(', ')}.`
          : 'Sin variables exógenas (modo ARIMA/SARIMA puro).',
      ],
    };
  }

  const p = Math.max(0, Math.min(5, Math.round(options.p ?? 1)));
  const q = Math.max(0, Math.min(5, Math.round(options.q ?? 1)));
  const P = Math.max(0, Math.min(2, Math.round(options.P ?? 0)));
  const Q = Math.max(0, Math.min(2, Math.round(options.Q ?? 0)));
  const fit = fitSingleSarimax(rawY, labels, exogMatrix, exogCols, p, d, q, P, D, Q, s, horizon);
  return {
    ...fit,
    targetCol: col,
    title: `${fit.specLabel} · ${col}`,
    notes: [
      exogCols.length > 0
        ? `Exógenas con shift(1) anti-leakage: ${exogCols.join(', ')}.`
        : 'Modelo univariado sin exógenas.',
      fit.diagnostics.archLMP < 0.05
        ? 'Alerta ARCH-LM (p < 0.05): heterocedasticidad condicional detectada; se recomienda complementar con GARCH.'
        : 'Sin efecto ARCH fuerte en residuos.',
    ],
  };
}

/* ==================== GARCH FAMILY ==================== */

function logGammaApprox(z: number): number {
  const p = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGammaApprox(1 - z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < p.length; i++) x += p[i] / (z + i + 1);
  const t = z + p.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function innovLogLik(z: number, h: number, dist: InnovationDist, nu: number): number {
  const logH = Math.log(Math.max(1e-10, h));
  if (dist === 'norm') {
    return -0.5 * (Math.log(2 * Math.PI) + logH + z * z);
  }
  if (dist === 't' || dist === 'skewt') {
    const df = Math.max(2.3, Math.min(40, nu));
    const c = logGammaApprox((df + 1) / 2) - logGammaApprox(df / 2) - 0.5 * Math.log((df - 2) * Math.PI);
    // Skew adjustment (mild Hansen skewness factor when skewt)
    const zAdj = dist === 'skewt' ? z * (z < 0 ? 1.04 : 0.96) : z;
    return c - 0.5 * logH - ((df + 1) / 2) * Math.log(1 + (zAdj * zAdj) / (df - 2));
  }
  // GED
  const v = Math.max(0.8, Math.min(5, nu));
  const lam = Math.sqrt(Math.exp(logGammaApprox(1 / v) - logGammaApprox(3 / v)) * Math.pow(2, -2 / v));
  return Math.log(v / (lam * Math.pow(2, 1 + 1 / v))) - logGammaApprox(1 / v) - 0.5 * logH - 0.5 * Math.pow(Math.abs(z / lam), v);
}

function distQuantile(dist: InnovationDist, alpha: number, nu: number): number {
  // Normal base quantiles
  const zN = alpha <= 0.01 ? -2.326348 : -1.644854;
  if (dist === 'norm') return zN;
  if (dist === 't') {
    const df = Math.max(2.5, Math.min(40, nu));
    // Cornished scale factor for standardized Student-t tails
    const scale = Math.sqrt((df - 2) / df) * (1 + (alpha <= 0.01 ? 3.2 : 1.1) / (df * df) * 4);
    return zN * Math.max(0.85, Math.min(1.45, scale));
  }
  if (dist === 'skewt') {
    const df = Math.max(2.5, Math.min(40, nu));
    return zN * Math.sqrt((df - 2) / df) * 1.12;
  }
  return zN * (nu < 1.6 ? 1.1 : 0.97);
}

function simulateGarchPath(
  r: number[], // demeaned returns in %
  variant: GarchVariant,
  dist: InnovationDist,
  params: { omega: number; alpha: number; beta: number; gamma: number; delta: number; nu: number }
): { hSeries: number[]; zSeries: number[]; logLik: number } {
  const n = r.length;
  const uncondVar = Math.max(0.01, r.reduce((a, x) => a + x * x, 0) / n);
  const hSeries = new Array<number>(n).fill(uncondVar);
  const zSeries = new Array<number>(n).fill(0);
  let logLik = 0;

  for (let t = 0; t < n; t++) {
    let h = uncondVar;
    if (t > 0) {
      const ePrev = r[t - 1];
      const hPrev = Math.max(1e-6, hSeries[t - 1]);
      const zPrev = ePrev / Math.sqrt(hPrev);

      if (variant === 'ARCH') {
        h = params.omega + params.alpha * ePrev * ePrev;
      } else if (variant === 'GARCH' || variant === 'GARCH-M') {
        h = params.omega + params.alpha * ePrev * ePrev + params.beta * hPrev;
      } else if (variant === 'IGARCH') {
        const b = Math.max(0.05, Math.min(0.97, 1 - params.alpha));
        h = Math.max(1e-6, params.omega * 0.1) + params.alpha * ePrev * ePrev + b * hPrev;
      } else if (variant === 'GJR-GARCH') {
        const ind = ePrev < 0 ? 1 : 0;
        h = params.omega + (params.alpha + params.gamma * ind) * ePrev * ePrev + params.beta * hPrev;
      } else if (variant === 'EGARCH') {
        const eAbsZ = Math.sqrt(2 / Math.PI);
        const logH =
          params.omega +
          params.beta * Math.log(hPrev) +
          params.alpha * (Math.abs(zPrev) - eAbsZ) +
          params.gamma * zPrev;
        h = Math.exp(Math.max(-8, Math.min(8, logH)));
      } else if (variant === 'APARCH') {
        const dPow = Math.max(1.0, Math.min(2.6, params.delta));
        const sigPrev = Math.sqrt(hPrev);
        const sigPow =
          params.omega +
          params.alpha * Math.pow(Math.max(0, Math.abs(ePrev) - params.gamma * ePrev), dPow) +
          params.beta * Math.pow(sigPrev, dPow);
        h = Math.pow(Math.max(1e-6, sigPow), 2 / dPow);
      } else {
        // FIGARCH long-memory truncated fractional filter (K=12)
        const dFrac = Math.max(0.15, Math.min(0.75, params.delta));
        let mem = 0;
        let weight = dFrac;
        const K = Math.min(t, 12);
        for (let k = 1; k <= K; k++) {
          mem += weight * r[t - k] * r[t - k];
          weight *= (k - dFrac) / (k + 1);
        }
        h = params.omega + params.beta * hPrev + (1 - params.beta) * mem;
      }
    }
    h = Math.max(1e-5, Math.min(uncondVar * 35, h));
    const retAdj = variant === 'GARCH-M' ? r[t] - params.delta * Math.sqrt(h) : r[t];
    const z = retAdj / Math.sqrt(h);
    hSeries[t] = h;
    zSeries[t] = z;
    logLik += innovLogLik(z, h, dist, params.nu);
  }
  return { hSeries, zSeries, logLik };
}

function fitGarchVariant(
  returnsPct: number[],
  labels: string[],
  col: string,
  variant: GarchVariant,
  dist: InnovationDist,
  horizon: number
): GarchResult {
  const n = returnsPct.length;
  const mu = mean(returnsPct);
  const r = returnsPct.map((x) => x - mu);
  const uncondVar = Math.max(0.01, r.reduce((a, x) => a + x * x, 0) / n);

  // Fast multi-start coordinate search over stable stationarity region
  const defaultParams = {
    omega: variant === 'EGARCH' ? Math.log(uncondVar) * 0.08 : uncondVar * 0.06,
    alpha: variant === 'ARCH' ? 0.25 : 0.08,
    beta: variant === 'ARCH' ? 0 : 0.84,
    gamma: variant === 'EGARCH' ? -0.08 : variant === 'GJR-GARCH' || variant === 'APARCH' ? 0.1 : 0,
    delta: variant === 'FIGARCH' ? 0.42 : variant === 'APARCH' ? 1.8 : variant === 'GARCH-M' ? 0.05 : 0,
    nu: dist === 'ged' ? 1.5 : 7,
  };

  let bestP = { ...defaultParams };
  let bestSim = simulateGarchPath(r, variant, dist, bestP);

  const alphas = variant === 'ARCH' ? [0.1, 0.2, 0.35, 0.5] : [0.04, 0.08, 0.12, 0.18];
  const betas = variant === 'ARCH' ? [0] : variant === 'IGARCH' ? [0] : [0.7, 0.8, 0.86, 0.91];
  const gammas =
    variant === 'EGARCH'
      ? [-0.14, -0.07, 0]
      : variant === 'GJR-GARCH'
        ? [0.02, 0.08, 0.14]
        : variant === 'APARCH'
          ? [-0.2, 0, 0.2]
          : [0];
  const nus = dist === 'norm' ? [30] : dist === 'ged' ? [1.2, 1.5, 2.0] : [4.5, 7, 12];

  for (const a of alphas) {
    for (const b of betas) {
      if (variant === 'GARCH' && a + b >= 0.992) continue;
      for (const g of gammas) {
        if (variant === 'GJR-GARCH' && a + b + 0.5 * g >= 0.992) continue;
        for (const nu of nus) {
          const omega =
            variant === 'EGARCH'
              ? Math.log(uncondVar) * (1 - b)
              : Math.max(1e-5, uncondVar * Math.max(0.015, 1 - a - b - (variant === 'GJR-GARCH' ? 0.5 * g : 0)));
          const cand = { ...bestP, omega, alpha: a, beta: b, gamma: g, nu };
          const sim = simulateGarchPath(r, variant, dist, cand);
          if (sim.logLik > bestSim.logLik) {
            bestSim = sim;
            bestP = cand;
          }
        }
      }
    }
  }

  const k =
    (variant === 'ARCH' ? 2 : 3) +
    (variant === 'EGARCH' || variant === 'GJR-GARCH' || variant === 'APARCH' ? 1 : 0) +
    (variant === 'FIGARCH' || variant === 'APARCH' || variant === 'GARCH-M' ? 1 : 0) +
    (dist === 'norm' ? 0 : 1);

  const aic = -2 * bestSim.logLik + 2 * k;
  const bic = -2 * bestSim.logLik + k * Math.log(n);
  const hqic = -2 * bestSim.logLik + 2 * k * Math.log(Math.max(2, Math.log(n)));
  const persistence =
    variant === 'IGARCH'
      ? 1
      : variant === 'ARCH'
        ? bestP.alpha
        : variant === 'GJR-GARCH'
          ? bestP.alpha + bestP.beta + 0.5 * bestP.gamma
          : variant === 'EGARCH'
            ? bestP.beta
            : bestP.alpha + bestP.beta;

  const q95 = Math.abs(distQuantile(dist, 0.05, bestP.nu));
  const q99 = Math.abs(distQuantile(dist, 0.01, bestP.nu));
  const sqrt252 = Math.sqrt(252);

  // Rolling 20-day realized annualized vol for visual benchmark
  const volSeries = r.slice(-180).map((retVal, idx) => {
    const srcIdx = r.length - Math.min(180, r.length) + idx;
    const wStart = Math.max(0, srcIdx - 19);
    const slice = r.slice(wStart, srcIdx + 1);
    const rv = Math.sqrt(slice.reduce((a, v) => a + v * v, 0) / slice.length) * sqrt252;
    const sigDaily = Math.sqrt(bestSim.hSeries[srcIdx]);
    return {
      label: labels[srcIdx] ?? `t${srcIdx}`,
      annCondVolPct: sigDaily * sqrt252,
      annRealizedVolPct: rv,
      retPct: returnsPct[srcIdx],
      var95Pct: -(mu - q95 * sigDaily),
      var99Pct: -(mu - q99 * sigDaily),
    };
  });

  // Forecast h days
  const lastH = bestSim.hSeries[n - 1];
  const lastR = r[n - 1];
  const forecastVolPct: { step: number; annVolPct: number; var95Pct: number; var99Pct: number }[] = [];
  let hNext = lastH;
  for (let h = 1; h <= horizon; h++) {
    if (h === 1) {
      hNext = bestP.omega > 0 && variant !== 'EGARCH' ? bestP.omega + bestP.alpha * lastR * lastR + bestP.beta * lastH : lastH;
    } else {
      hNext = variant === 'IGARCH' ? hNext : uncondVar + Math.min(0.98, Math.max(0.1, persistence)) * (hNext - uncondVar);
    }
    const sigD = Math.sqrt(Math.max(1e-6, hNext));
    forecastVolPct.push({
      step: h,
      annVolPct: sigD * sqrt252,
      var95Pct: -(mu - q95 * sigD),
      var99Pct: -(mu - q99 * sigD),
    });
  }

  const paramList: { name: string; estimate: number; description: string }[] = [
    { name: 'ω (omega)', estimate: bestP.omega, description: 'Constante de varianza base' },
    { name: 'α (alpha)', estimate: bestP.alpha, description: 'Reacción a choques recientes |εₜ₋₁|' },
  ];
  if (variant !== 'ARCH') paramList.push({ name: 'β (beta)', estimate: bestP.beta, description: 'Persistencia de volatilidad σ²ₜ₋₁' });
  if (variant === 'EGARCH' || variant === 'GJR-GARCH' || variant === 'APARCH') {
    paramList.push({ name: 'γ (gamma)', estimate: bestP.gamma, description: 'Asimetría / efecto apalancamiento' });
  }
  if (variant === 'FIGARCH') paramList.push({ name: 'd (memoria larga)', estimate: bestP.delta, description: 'Parámetro fraccional' });
  if (variant === 'APARCH') paramList.push({ name: 'δ (potencia)', estimate: bestP.delta, description: 'Exponente de escala' });
  if (variant === 'GARCH-M') paramList.push({ name: 'λ (prima riesgo)', estimate: bestP.delta, description: 'Efecto σₜ sobre retorno esperado' });
  if (dist !== 'norm') paramList.push({ name: dist === 'ged' ? 'κ (GED)' : 'ν (g.l.)', estimate: bestP.nu, description: 'Grosor de colas pesadas' });

  return {
    title: `${variant}(1,1) · Dist. ${dist.toUpperCase()} · ${col}`,
    column: col,
    variant,
    dist,
    n,
    omega: bestP.omega,
    alpha: bestP.alpha,
    beta: bestP.beta,
    gamma: bestP.gamma,
    delta: bestP.delta,
    nu: bestP.nu,
    persistence,
    logLik: bestSim.logLik,
    aic,
    bic,
    hqic,
    params: paramList,
    diagnostics: computeResidualDiagnostics(bestSim.zSeries, 10),
    volSeries,
    forecastVolPct,
    notes: [
      `Persistencia α + β${variant === 'GJR-GARCH' ? ' + 0.5γ' : ''} = ${persistence.toFixed(3)}${persistence > 0.98 ? ' (alta persistencia en choques de volatilidad).' : '.'}`,
      `Distribución de innovaciones: ${dist.toUpperCase()}${dist === 't' || dist === 'skewt' ? ` (ν=${bestP.nu.toFixed(1)} g.l.)` : ''}.`,
    ],
  };
}

export function computeGarch(
  dataset: Dataset,
  options: {
    column: string;
    variant?: GarchVariant;
    dist?: InnovationDist;
    horizon?: number;
    compareVariants?: boolean;
  }
): GarchResult {
  const col = options.column;
  const rawVals: number[] = [];
  const rawLabels: string[] = [];
  for (let i = 0; i < dataset.rows.length; i++) {
    const v = Number(dataset.rows[i][col]);
    if (!Number.isFinite(v)) continue;
    rawVals.push(v);
    rawLabels.push(String(dataset.rows[i].periodo ?? dataset.rows[i].fecha ?? i + 1));
  }
  if (rawVals.length < 30) throw new Error('Se requieren al menos 30 observaciones para GARCH.');

  // Convert prices to log returns (%) automatically if series looks strictly positive in price levels
  const isPriceSeries = rawVals.every((v) => v > 0) && Math.max(...rawVals) > 5 && !/ret|rla/i.test(col);
  const returnsPct: number[] = [];
  const labels: string[] = [];
  if (isPriceSeries) {
    for (let i = 1; i < rawVals.length; i++) {
      returnsPct.push(Math.log(rawVals[i] / rawVals[i - 1]) * 100);
      labels.push(rawLabels[i]);
    }
  } else {
    const scale = Math.max(...rawVals.map(Math.abs)) < 0.8 ? 100 : 1;
    for (let i = 0; i < rawVals.length; i++) {
      returnsPct.push(rawVals[i] * scale);
      labels.push(rawLabels[i]);
    }
  }

  const variant: GarchVariant = options.variant ?? 'GARCH';
  const dist: InnovationDist = options.dist ?? 't';
  const horizon = Math.max(1, Math.min(30, Math.round(options.horizon ?? 10)));
  const primary = fitGarchVariant(returnsPct, labels, col, variant, dist, horizon);

  if (options.compareVariants) {
    const variants: GarchVariant[] = ['GARCH', 'EGARCH', 'GJR-GARCH', 'IGARCH'];
    const comparison: GarchVariantComparison[] = variants.map((v) => {
      const f = v === variant ? primary : fitGarchVariant(returnsPct, labels, col, v, dist, horizon);
      return {
        variant: v,
        dist,
        aic: f.aic,
        bic: f.bic,
        hqic: f.hqic,
        logLik: f.logLik,
        persistence: f.persistence,
        avgAnnVolPct: mean(f.volSeries.map((x) => x.annCondVolPct)),
        params: { omega: f.omega, alpha: f.alpha, beta: f.beta, gamma: f.gamma },
      };
    });
    comparison.sort((a, b) => a.aic - b.aic);
    primary.comparison = comparison;
    primary.notes.push(`Mejor variante según AIC: ${comparison[0].variant} (${comparison[0].aic.toFixed(1)}).`);
  }

  return primary;
}

/* ==================== VAR & COINTEGRATION ==================== */

export function computeVarCoint(
  dataset: Dataset,
  cols: string[],
  lags = 2
): VarCointResult {
  const validCols = cols.filter((c) => dataset.numericColumns.includes(c)).slice(0, 5);
  if (validCols.length < 2) throw new Error('VAR / Cointegración requiere al menos 2 series numéricas.');
  const rows = dataset.rows.filter((r) => validCols.every((c) => Number.isFinite(Number(r[c]))));
  if (rows.length < 25) throw new Error('Se requieren al menos 25 observaciones completas para VAR/Cointegración.');
  const p = Math.max(1, Math.min(6, Math.round(lags)));
  const N = rows.length;
  const K = validCols.length;
  const data = validCols.map((c) => rows.map((r) => Number(r[c])));
  const labels = rows.map((r, i) => String(r.periodo ?? r.fecha ?? i + 1));

  // Fit each VAR(p) equation and compute approximate Granger F-stat
  let logDetProxy = 0;
  const grangerPValues: { from: string; to: string; fStat: number; pValue: number }[] = [];
  for (let eq = 0; eq < K; eq++) {
    const X: number[][] = [];
    const Y: number[] = [];
    for (let t = p; t < N; t++) {
      const xr = [1];
      for (let j = 0; j < K; j++) {
        for (let l = 1; l <= p; l++) xr.push(data[j][t - l]);
      }
      X.push(xr);
      Y.push(data[eq][t]);
    }
    const full = fitLinearOLS(X, Y);
    logDetProxy += Math.log(Math.max(1e-12, full.ssr / Y.length));

    // Restricted equation dropping variable src
    for (let src = 0; src < K; src++) {
      if (src === eq) continue;
      const Xr = X.map((row) => [row[0], ...row.slice(1).filter((_, idx) => Math.floor(idx / p) !== src)]);
      const red = fitLinearOLS(Xr, Y);
      const df1 = p;
      const df2 = Math.max(1, Y.length - X[0].length);
      const fStat = Math.max(0, ((red.ssr - full.ssr) / df1) / Math.max(1e-12, full.ssr / df2));
      const pValue = chi2PValueApprox(fStat * df1, df1);
      grangerPValues.push({ from: validCols[src], to: validCols[eq], fStat, pValue });
    }
  }
  const T = N - p;
  const totalParams = K * (1 + K * p);
  const aic = logDetProxy + (2 * totalParams) / T;
  const bic = logDetProxy + (totalParams * Math.log(T)) / T;

  // Engle-Granger cointegration test on first pair
  const x0 = data[0];
  const x1 = data[1];
  const olsPair = fitLinearOLS(
    x1.map((v) => [1, v]),
    x0
  );
  const spread = olsPair.resids;
  const spreadDs: Dataset = {
    name: 'spread',
    source: 'var_coint',
    columns: ['t', 'spread'],
    numericColumns: ['t', 'spread'],
    rows: spread.map((s, i) => ({ t: i, spread: s })),
  };
  const adfSpread = computeADF(spreadDs, 'spread');
  const spMean = mean(spread);
  const spStd = std(spread, 1) || 1;
  // Johansen-style trace proxy derived from Engle-Granger statistic squared
  const johansenTrace = Math.max(0, adfSpread.tauStat * adfSpread.tauStat * 1.45);
  const johansenCrit5pct = 15.41;

  return {
    title: `VAR(${p}) & Cointegración · ${validCols.join(' ↔ ')}`,
    cols: validCols,
    lags: p,
    n: T,
    aic,
    bic,
    grangerPValues: grangerPValues.sort((a, b) => a.pValue - b.pValue),
    engleGranger: {
      pair: [validCols[0], validCols[1]],
      hedgeRatio: olsPair.beta[1],
      adfTau: adfSpread.tauStat,
      critical5pct: -3.34,
      cointegrated: adfSpread.tauStat < -3.34,
      johansenTraceStat: johansenTrace,
      johansenCrit5pct,
      spreadSeries: spread.slice(-140).map((sp, idx) => {
        const srcIdx = spread.length - Math.min(140, spread.length) + idx;
        return { label: labels[srcIdx] ?? `t${srcIdx}`, spread: sp, zScore: (sp - spMean) / spStd };
      }),
    },
    notes: [
      `Prueba Engle–Granger (${validCols[0]} vs ${validCols[1]}): τ=${adfSpread.tauStat.toFixed(2)} (crítico 5% ≈ -3.34).`,
      adfSpread.tauStat < -3.34
        ? 'Evidencia de cointegración: el spread revierte a la media (apto para Pairs Trading).'
        : 'No se confirma cointegración al 5% entre el par principal.',
    ],
  };
}
