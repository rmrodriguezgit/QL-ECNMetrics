import { mean, studentTCrit } from './stats';
import { RegressionResult } from './types';

export interface FitBandPoint {
  x: number;
  yHat: number;
  low: number;
  high: number;
}

export interface FitBandResult {
  isSimple: boolean;
  tCrit: number;
  s: number;
  curve: FitBandPoint[];
  obsLow: number[];
  obsHigh: number[];
}

export interface ResidualBandResult {
  tCrit: number;
  s: number;
  halfWidth: number;
  outside: boolean[];
  insideCount: number;
  insidePct: number;
}

export interface ResidualBin {
  x0: number;
  x1: number;
  mid: number;
  count: number;
}

export interface ResidualDistributionResult {
  bins: ResidualBin[];
  binWidth: number;
  curve: { x: number; y: number }[];
  maxCount: number;
  minX: number;
  maxX: number;
  mean: number;
  sd: number;
  skewness: number | null;
  excessKurtosis: number | null;
}

function safeTCrit(dfResid: number): number {
  const df = Math.max(1, Math.round(dfResid));
  const t = studentTCrit(0.05, df);
  return Number.isFinite(t) && t > 0 ? t : 1.96;
}

/**
 * Exact 95% confidence band around the fitted mean response E[y|x]:
 *   - Simple OLS: y_hat(x) +/- t_{0.975, df} * s * sqrt(1/n + (x - x_bar)^2 / Sxx)
 *   - Multiple OLS: y_hat_i +/- t_{0.975, df} * s * sqrt(h_ii)
 */
export function computeFitBand(data: RegressionResult, gridSteps = 48): FitBandResult {
  const n = data.actual.length;
  const s = data.dfResid > 0 ? Math.sqrt(data.ssr / data.dfResid) : 0;
  const tCrit = safeTCrit(data.dfResid);
  const isSimple =
    data.xCols.length === 1 &&
    Array.isArray(data.xMatrix) &&
    data.xMatrix.length === n &&
    data.coefficients.length >= 2;

  if (isSimple) {
    const xs = data.xMatrix!.map((row) => row[1]);
    const xBar = mean(xs);
    const sxx = xs.reduce((acc, x) => acc + (x - xBar) ** 2, 0);
    const b0 = data.coefficients[0].estimate;
    const b1 = data.coefficients[1].estimate;
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const steps = Math.max(8, gridSteps);

    const curve: FitBandPoint[] = Array.from({ length: steps }, (_, i) => {
      const x = xMin + ((xMax - xMin) * i) / (steps - 1);
      const yHat = b0 + b1 * x;
      const seFit = sxx > 0 ? s * Math.sqrt(1 / n + ((x - xBar) ** 2) / sxx) : s / Math.sqrt(Math.max(1, n));
      return {
        x,
        yHat,
        low: yHat - tCrit * seFit,
        high: yHat + tCrit * seFit,
      };
    });

    const obsLow = xs.map((x, i) => {
      const seFit = sxx > 0 ? s * Math.sqrt(1 / n + ((x - xBar) ** 2) / sxx) : s / Math.sqrt(Math.max(1, n));
      return data.fitted[i] - tCrit * seFit;
    });
    const obsHigh = xs.map((x, i) => {
      const seFit = sxx > 0 ? s * Math.sqrt(1 / n + ((x - xBar) ** 2) / sxx) : s / Math.sqrt(Math.max(1, n));
      return data.fitted[i] + tCrit * seFit;
    });

    return { isSimple: true, tCrit, s, curve, obsLow, obsHigh };
  }

  // Multiple OLS: exact mean IC 95% from leverage h_ii
  const obsLow = data.fitted.map((fh, i) => {
    const h = data.leverage?.[i];
    const seFit = Number.isFinite(h) && (h as number) >= 0 ? s * Math.sqrt(h as number) : s / Math.sqrt(Math.max(1, n));
    return fh - tCrit * seFit;
  });
  const obsHigh = data.fitted.map((fh, i) => {
    const h = data.leverage?.[i];
    const seFit = Number.isFinite(h) && (h as number) >= 0 ? s * Math.sqrt(h as number) : s / Math.sqrt(Math.max(1, n));
    return fh + tCrit * seFit;
  });

  // Smooth hyperbolic 95% CI envelope along y_hat (avoids sawtooth spikes from varying leverage at similar y_hat)
  const fBar = mean(data.fitted);
  const sff = data.fitted.reduce((acc, fh) => acc + (fh - fBar) ** 2, 0);
  const fMin = Math.min(...data.fitted);
  const fMax = Math.max(...data.fitted);
  const steps = Math.max(8, gridSteps);
  const curve: FitBandPoint[] = Array.from({ length: steps }, (_, i) => {
    const x = fMin + ((fMax - fMin) * i) / (steps - 1);
    const seFit = sff > 0 ? s * Math.sqrt(1 / Math.max(1, n) + ((x - fBar) ** 2) / sff) : s / Math.sqrt(Math.max(1, n));
    return {
      x,
      yHat: x,
      low: x - tCrit * seFit,
      high: x + tCrit * seFit,
    };
  });

  return { isSimple: false, tCrit, s, curve, obsLow, obsHigh };
}

/**
 * 95% reference band for residuals vs fitted values: +/- t_{0.975, df} * s.
 */
export function computeResidualBand(data: RegressionResult): ResidualBandResult {
  const s = data.dfResid > 0 ? Math.sqrt(data.ssr / data.dfResid) : 0;
  const tCrit = safeTCrit(data.dfResid);
  const halfWidth = tCrit * s;
  const outside = data.residuals.map((e) => halfWidth > 0 && Math.abs(e) > halfWidth);
  const insideCount = outside.filter((flag) => !flag).length;
  const insidePct = data.residuals.length > 0 ? (insideCount / data.residuals.length) * 100 : 100;
  return { tCrit, s, halfWidth, outside, insideCount, insidePct };
}

/**
 * Residual histogram + overlaid Normal(0, sd^2) density curve scaled to counts,
 * plus sample mean, sd, skewness, and excess kurtosis.
 */
export function computeResidualDistribution(residuals: number[], curveSteps = 60): ResidualDistributionResult {
  const n = residuals.length;
  if (n === 0) {
    return {
      bins: [],
      binWidth: 1,
      curve: [],
      maxCount: 1,
      minX: -1,
      maxX: 1,
      mean: 0,
      sd: 0,
      skewness: null,
      excessKurtosis: null,
    };
  }

  const m = mean(residuals);
  const m2 = residuals.reduce((acc, e) => acc + (e - m) ** 2, 0) / n;
  const sd = n > 1 ? Math.sqrt((m2 * n) / (n - 1)) : Math.sqrt(m2);
  const popSd = Math.sqrt(m2);

  let skewness: number | null = null;
  let excessKurtosis: number | null = null;
  if (n >= 3 && popSd > 0) {
    const m3 = residuals.reduce((acc, e) => acc + (e - m) ** 3, 0) / n;
    const m4 = residuals.reduce((acc, e) => acc + (e - m) ** 4, 0) / n;
    skewness = m3 / popSd ** 3;
    excessKurtosis = m4 / popSd ** 4 - 3;
  }

  const dataMin = Math.min(...residuals);
  const dataMax = Math.max(...residuals);
  const spanRef = Math.max(sd * 2.6, Math.abs(dataMin), Math.abs(dataMax), 1e-6);
  const minX = Math.min(dataMin, -spanRef * 0.9);
  const maxX = Math.max(dataMax, spanRef * 0.9);
  const rawSpan = maxX - minX || 1;
  const binCount = Math.max(5, Math.min(16, Math.ceil(1 + 3.322 * Math.log10(Math.max(2, n)))));
  const binWidth = rawSpan / binCount;

  const bins: ResidualBin[] = Array.from({ length: binCount }, (_, i) => {
    const x0 = minX + i * binWidth;
    const x1 = x0 + binWidth;
    return { x0, x1, mid: (x0 + x1) / 2, count: 0 };
  });

  for (const e of residuals) {
    const idx = Math.max(0, Math.min(binCount - 1, Math.floor((e - minX) / binWidth)));
    bins[idx].count += 1;
  }

  const sigma = sd > 0 ? sd : rawSpan / 4;
  const coeff = (n * binWidth) / (sigma * Math.sqrt(2 * Math.PI));
  const steps = Math.max(24, curveSteps);
  const curve = Array.from({ length: steps }, (_, i) => {
    const x = minX + (rawSpan * i) / (steps - 1);
    const z = x / sigma;
    return { x, y: coeff * Math.exp(-0.5 * z * z) };
  });

  const maxBin = Math.max(...bins.map((b) => b.count), 0);
  const maxCurve = Math.max(...curve.map((p) => p.y), 0);
  const maxCount = Math.max(1, maxBin, maxCurve);

  return {
    bins,
    binWidth,
    curve,
    maxCount,
    minX,
    maxX,
    mean: m,
    sd,
    skewness,
    excessKurtosis,
  };
}
