export type ScalerKind =
  | 'StandardScaler'
  | 'MinMaxScaler'
  | 'RobustScaler'
  | 'QuantileTransformer'
  | 'None';

export type TaskKind = 'regression' | 'classification_bin' | 'classification_multi';

export type FitStatus = 'good_fit' | 'overfitting' | 'underfitting';

export interface RegressionMetrics {
  n: number;
  mae: number; // MAE / MSA (Mean Absolute Error)
  mse: number;
  rmse: number;
  r2: number;
  adjR2: number;
  directionalAccuracy: number; // % matching sign of y
  sharpeRatio: number; // annualized strategy Sharpe using sign(yHat) * y
}

export interface ClassificationMetrics {
  n: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number | null;
  logLoss: number;
  brierScore: number;
  confusionMatrix: number[][];
  labels: string[];
  threshold?: number;
}

export interface SplitMetrics {
  task: TaskKind;
  regression?: RegressionMetrics;
  classification?: ClassificationMetrics;
  extra?: Record<string, number>;
}

export interface FitDiagnostic {
  status: FitStatus;
  label: string;
  severity: 'ok' | 'warn' | 'alert';
  trainMetricLabel: string;
  valMetricLabel: string;
  trainMetric: number;
  valMetric: number;
  testMetric: number | null;
  gapPct: number;
  rationale: string;
  recommendations: string[];
}

export interface FittedScaler {
  kind: ScalerKind;
  fitRowCount: number; // Always equals TR.length to audit anti-leakage
  means: number[];
  stds: number[];
  mins: number[];
  maxs: number[];
  medians: number[];
  iqrs: number[];
  quantiles: number[][]; // sorted TR reference samples per column
}

function sortedCopy(arr: number[]): number[] {
  return [...arr].sort((a, b) => a - b);
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * Math.max(0, Math.min(1, q));
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const t = pos - lo;
  return sorted[lo] * (1 - t) + sorted[hi] * t;
}

/**
 * Fits a scaler exclusively on the training matrix X_TR to guarantee zero data leakage.
 */
export function fitScaler(Xtr: number[][], kind: ScalerKind): FittedScaler {
  const n = Xtr.length;
  const p = n > 0 ? Xtr[0].length : 0;
  const means: number[] = [];
  const stds: number[] = [];
  const mins: number[] = [];
  const maxs: number[] = [];
  const medians: number[] = [];
  const iqrs: number[] = [];
  const quantiles: number[][] = [];

  for (let j = 0; j < p; j++) {
    const col = Xtr.map((r) => (Number.isFinite(r[j]) ? r[j] : 0));
    const m = col.reduce((a, b) => a + b, 0) / Math.max(1, n);
    const v = col.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, n);
    const sd = Math.sqrt(v) || 1;
    const s = sortedCopy(col);
    const mn = s[0] ?? 0;
    const mx = s[s.length - 1] ?? 1;
    const med = quantile(s, 0.5);
    const q1 = quantile(s, 0.25);
    const q3 = quantile(s, 0.75);
    const iqr = q3 - q1 || 1;

    // Store up to 51 empirical quantile knots for QuantileTransformer
    const knots: number[] = [];
    const kCount = Math.min(51, Math.max(5, s.length));
    for (let k = 0; k < kCount; k++) {
      knots.push(quantile(s, k / (kCount - 1)));
    }

    means.push(m);
    stds.push(sd);
    mins.push(mn);
    maxs.push(mx);
    medians.push(med);
    iqrs.push(iqr);
    quantiles.push(knots);
  }

  return { kind, fitRowCount: n, means, stds, mins, maxs, medians, iqrs, quantiles };
}

function approxInvNormal(p: number): number {
  const clamped = Math.max(1e-4, Math.min(1 - 1e-4, p));
  // Peter J. Acklam rational approximation
  const a1 = -39.69683028665376, a2 = 220.9460984245205, a3 = -275.9285104469687;
  const a4 = 138.3577518672690, a5 = -30.66479806614716, a6 = 2.506628277459239;
  const b1 = -54.47609879822406, b2 = 161.5858368580409, b3 = -155.6989798598866;
  const b4 = 66.80131188771972, b5 = -13.28068155288572;
  const c1 = -0.007784894002430293, c2 = -0.3223964580411365, c3 = -2.400758277161838;
  const c4 = -2.549732539343734, c5 = 4.374664141464968, c6 = 2.938163982698783;
  const d1 = 0.007784695709041462, d2 = 0.3224671290700398, d3 = 2.445134137142996, d4 = 3.754408661907416;
  const plow = 0.02425;
  const phigh = 1 - plow;
  let q: number;
  let r: number;
  if (clamped < plow) {
    q = Math.sqrt(-2 * Math.log(clamped));
    return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1);
  }
  if (clamped <= phigh) {
    q = clamped - 0.5;
    r = q * q;
    return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1);
  }
  q = Math.sqrt(-2 * Math.log(1 - clamped));
  return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1);
}

/**
 * Applies a previously fitted scaler (from TR) onto any matrix (TR, VA, or TE).
 */
export function transformWithScaler(X: number[][], scaler: FittedScaler): number[][] {
  if (scaler.kind === 'None') return X.map((r) => [...r]);
  return X.map((row) =>
    row.map((val, j) => {
      const v = Number.isFinite(val) ? val : 0;
      switch (scaler.kind) {
        case 'StandardScaler':
          return (v - scaler.means[j]) / (scaler.stds[j] || 1);
        case 'MinMaxScaler': {
          const span = (scaler.maxs[j] - scaler.mins[j]) || 1;
          return (v - scaler.mins[j]) / span;
        }
        case 'RobustScaler':
          return (v - scaler.medians[j]) / (scaler.iqrs[j] || 1);
        case 'QuantileTransformer': {
          const knots = scaler.quantiles[j];
          if (!knots || knots.length < 2) return 0;
          let lo = 0;
          let hi = knots.length - 1;
          if (v <= knots[0]) return approxInvNormal(0.01);
          if (v >= knots[hi]) return approxInvNormal(0.99);
          while (hi - lo > 1) {
            const mid = (lo + hi) >> 1;
            if (knots[mid] <= v) lo = mid;
            else hi = mid;
          }
          const span = knots[hi] - knots[lo];
          const frac = span > 0 ? (v - knots[lo]) / span : 0.5;
          const u = (lo + frac) / (knots.length - 1);
          return Math.max(-3.5, Math.min(3.5, approxInvNormal(u)));
        }
        default:
          return v;
      }
    })
  );
}

export function computeRegressionMetrics(
  yTrue: number[],
  yPred: number[],
  nFeatures: number
): RegressionMetrics {
  const n = Math.min(yTrue.length, yPred.length);
  if (n === 0) {
    return { n: 0, mae: 0, mse: 0, rmse: 0, r2: 0, adjR2: 0, directionalAccuracy: 0, sharpeRatio: 0 };
  }
  let absSum = 0;
  let sqSum = 0;
  let meanY = 0;
  let dirHits = 0;
  const stratRets: number[] = [];

  for (let i = 0; i < n; i++) {
    meanY += yTrue[i];
  }
  meanY /= n;

  let sst = 0;
  for (let i = 0; i < n; i++) {
    const err = yTrue[i] - yPred[i];
    absSum += Math.abs(err);
    sqSum += err * err;
    sst += (yTrue[i] - meanY) ** 2;
    const sTrue = yTrue[i] > 0 ? 1 : yTrue[i] < 0 ? -1 : 0;
    const sPred = yPred[i] > 0 ? 1 : yPred[i] < 0 ? -1 : 0;
    if (sTrue === sPred) dirHits += 1;
    stratRets.push(sPred * yTrue[i]);
  }

  const mae = absSum / n;
  const mse = sqSum / n;
  const rmse = Math.sqrt(mse);
  const r2 = sst > 1e-12 ? 1 - sqSum / sst : 0;
  const adjR2 = n > nFeatures + 1 ? 1 - (1 - r2) * ((n - 1) / (n - nFeatures - 1)) : r2;

  const meanRet = stratRets.reduce((a, b) => a + b, 0) / n;
  const varRet = stratRets.reduce((a, b) => a + (b - meanRet) ** 2, 0) / Math.max(1, n - 1);
  const sdRet = Math.sqrt(varRet);
  const sharpeRatio = sdRet > 1e-12 ? (meanRet / sdRet) * Math.sqrt(252) : 0;

  return {
    n,
    mae,
    mse,
    rmse,
    r2,
    adjR2,
    directionalAccuracy: dirHits / n,
    sharpeRatio,
  };
}

export function computeRocAucBinary(yTrue: number[], probs: number[]): number | null {
  const n = Math.min(yTrue.length, probs.length);
  if (n < 2) return null;
  const pairs = [];
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < n; i++) {
    const y = yTrue[i] >= 0.5 ? 1 : 0;
    if (y === 1) pos += 1;
    else neg += 1;
    pairs.push({ y, p: probs[i] });
  }
  if (pos === 0 || neg === 0) return null;
  pairs.sort((a, b) => a.p - b.p);
  // Assign average ranks for ties
  let rankSumPos = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && pairs[j + 1].p === pairs[i].p) j += 1;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) {
      if (pairs[k].y === 1) rankSumPos += avgRank;
    }
    i = j + 1;
  }
  return (rankSumPos - (pos * (pos + 1)) / 2) / (pos * neg);
}

export function computeBinaryClassificationMetrics(
  yTrue: number[],
  probs: number[],
  threshold = 0.5
): ClassificationMetrics {
  const n = Math.min(yTrue.length, probs.length);
  if (n === 0) {
    return {
      n: 0,
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
      rocAuc: null,
      logLoss: 0,
      brierScore: 0,
      confusionMatrix: [[0, 0], [0, 0]],
      labels: ['0 (Baja)', '1 (Alza)'],
      threshold,
    };
  }
  let tp = 0, tn = 0, fp = 0, fn = 0;
  let ll = 0;
  let brier = 0;
  for (let i = 0; i < n; i++) {
    const yt = yTrue[i] >= 0.5 ? 1 : 0;
    const p = Math.max(1e-7, Math.min(1 - 1e-7, probs[i]));
    const yp = p >= threshold ? 1 : 0;
    if (yt === 1 && yp === 1) tp += 1;
    else if (yt === 0 && yp === 0) tn += 1;
    else if (yt === 0 && yp === 1) fp += 1;
    else fn += 1;
    ll += -(yt * Math.log(p) + (1 - yt) * Math.log(1 - p));
    brier += (p - yt) ** 2;
  }
  const accuracy = (tp + tn) / n;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    n,
    accuracy,
    precision,
    recall,
    f1,
    rocAuc: computeRocAucBinary(yTrue, probs),
    logLoss: ll / n,
    brierScore: brier / n,
    confusionMatrix: [
      [tn, fp],
      [fn, tp],
    ],
    labels: ['0 (Baja)', '1 (Alza)'],
    threshold,
  };
}

export function computeMulticlassMetrics(
  yTrue: number[],
  probMatrix: number[][],
  labels = ['Venta (-1)', 'Mantener (0)', 'Compra (+1)']
): ClassificationMetrics {
  const n = Math.min(yTrue.length, probMatrix.length);
  const K = labels.length;
  const cm: number[][] = Array.from({ length: K }, () => new Array(K).fill(0));
  if (n === 0) {
    return {
      n: 0,
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
      rocAuc: null,
      logLoss: 0,
      brierScore: 0,
      confusionMatrix: cm,
      labels,
    };
  }
  let hits = 0;
  let ll = 0;
  let brier = 0;
  for (let i = 0; i < n; i++) {
    const yt = Math.max(0, Math.min(K - 1, Math.round(yTrue[i])));
    const row = probMatrix[i];
    let yp = 0;
    for (let k = 1; k < K; k++) {
      if ((row[k] ?? 0) > (row[yp] ?? 0)) yp = k;
    }
    cm[yt][yp] += 1;
    if (yt === yp) hits += 1;
    const pk = Math.max(1e-7, Math.min(1, row[yt] ?? 1 / K));
    ll += -Math.log(pk);
    for (let k = 0; k < K; k++) {
      const target = k === yt ? 1 : 0;
      brier += ((row[k] ?? 0) - target) ** 2;
    }
  }
  let macroP = 0, macroR = 0, macroF1 = 0;
  for (let k = 0; k < K; k++) {
    const tp = cm[k][k];
    const colSum = cm.reduce((a, r) => a + r[k], 0);
    const rowSum = cm[k].reduce((a, v) => a + v, 0);
    const p = colSum > 0 ? tp / colSum : 0;
    const r = rowSum > 0 ? tp / rowSum : 0;
    macroP += p;
    macroR += r;
    macroF1 += p + r > 0 ? (2 * p * r) / (p + r) : 0;
  }

  return {
    n,
    accuracy: hits / n,
    precision: macroP / K,
    recall: macroR / K,
    f1: macroF1 / K,
    rocAuc: null,
    logLoss: ll / n,
    brierScore: brier / n,
    confusionMatrix: cm,
    labels,
  };
}

/**
 * Automatic pedagogical & quantitative diagnostic for Overfitting vs Underfitting vs Good Fit.
 */
export function diagnoseFit(
  tr: SplitMetrics,
  va: SplitMetrics,
  te: SplitMetrics | null,
  options: { overfitGapPct?: number; minR2Good?: number } = {}
): FitDiagnostic {
  const gapThreshold = options.overfitGapPct ?? 20;
  const minR2 = options.minR2Good ?? 0.05;

  if (tr.task === 'regression' && tr.regression && va.regression) {
    const trRmse = tr.regression.rmse;
    const vaRmse = va.regression.rmse;
    const teRmse = te?.regression?.rmse ?? null;
    const trR2 = tr.regression.r2;
    const vaR2 = va.regression.r2;
    const gapPct = trRmse > 1e-12 ? ((vaRmse - trRmse) / trRmse) * 100 : vaRmse > 0 ? 100 : 0;

    // Underfitting: R2 very low on both TR and VA (or negative)
    if (trR2 < minR2 && vaR2 < minR2 && gapPct <= gapThreshold) {
      return {
        status: 'underfitting',
        label: 'Subajuste (Underfitting · Alto Sesgo)',
        severity: 'warn',
        trainMetricLabel: 'RMSE TR',
        valMetricLabel: 'RMSE VA',
        trainMetric: trRmse,
        valMetric: vaRmse,
        testMetric: teRmse,
        gapPct,
        rationale: `Error elevado tanto en entrenamiento (R² TR = ${trR2.toFixed(3)}) como en validación (R² VA = ${vaR2.toFixed(3)}). El modelo no captura suficiente señal en las features actuales.`,
        recommendations: [
          'Aumentar capacidad del modelo (más capas ocultas o subir unidades de 32 → 128).',
          'Agregar features o lags autorregresivos (t-1…t-5) e indicadores TA adicionales.',
          'Cambiar activación a LeakyReLU / GELU / SiLU o incrementar épocas y learning rate.',
          'Reducir penalización L1/L2 o Dropout excesivo.',
        ],
      };
    }

    // Overfitting: VA error significantly worse than TR or large R2 drop
    if (gapPct > gapThreshold || (trR2 - vaR2 > 0.25 && trR2 > 0.2)) {
      return {
        status: 'overfitting',
        label: 'Sobreajuste (Overfitting · Alta Varianza)',
        severity: 'alert',
        trainMetricLabel: 'RMSE TR',
        valMetricLabel: 'RMSE VA',
        trainMetric: trRmse,
        valMetric: vaRmse,
        testMetric: teRmse,
        gapPct,
        rationale: `El error en validación supera al de entrenamiento en ${gapPct.toFixed(1)}% (umbral ${gapThreshold}%), con R² TR = ${trR2.toFixed(3)} vs R² VA = ${vaR2.toFixed(3)}. El modelo memoriza ruido de TR.`,
        recommendations: [
          'Activar o subir Dropout (0.20–0.40) en las capas ocultas.',
          'Incrementar Weight Decay (L2) o usar Ridge/ElasticNet.',
          'Reducir unidades por capa o profundidad del árbol (max_depth).',
          'Habilitar EarlyStopping (paciencia 5–10 épocas) y simplificar features redundantes.',
        ],
      };
    }

    return {
      status: 'good_fit',
      label: 'Ajuste Óptimo (Generalización Saludable)',
      severity: 'ok',
      trainMetricLabel: 'RMSE TR',
      valMetricLabel: 'RMSE VA',
      trainMetric: trRmse,
      valMetric: vaRmse,
      testMetric: teRmse,
      gapPct,
      rationale: `Convergencia consistente entre entrenamiento (RMSE = ${trRmse.toFixed(4)}, R² = ${trR2.toFixed(3)}) y validación (RMSE = ${vaRmse.toFixed(4)}, R² = ${vaR2.toFixed(3)}) con brecha de ${gapPct.toFixed(1)}%.`,
      recommendations: [
        'Mantener esta arquitectura como línea base y validar estabilidad en el bloque de prueba (TE).',
        'Probar validación temporal por ventanas (walk-forward) para confirmar robustez ante cambios de régimen.',
      ],
    };
  }

  // Classification diagnostic
  const trAcc = tr.classification?.accuracy ?? 0;
  const vaAcc = va.classification?.accuracy ?? 0;
  const teAcc = te?.classification?.accuracy ?? null;
  const trLoss = tr.classification?.logLoss ?? 0;
  const vaLoss = va.classification?.logLoss ?? 0;
  const gapPct = trLoss > 1e-12 ? ((vaLoss - trLoss) / trLoss) * 100 : (trAcc - vaAcc) * 100;
  const baseAcc = tr.task === 'classification_multi' ? 0.36 : 0.52;

  if (trAcc < baseAcc && vaAcc < baseAcc) {
    return {
      status: 'underfitting',
      label: 'Subajuste (Underfitting · Alto Sesgo)',
      severity: 'warn',
      trainMetricLabel: 'Log-Loss TR',
      valMetricLabel: 'Log-Loss VA',
      trainMetric: trLoss,
      valMetric: vaLoss,
      testMetric: te?.classification?.logLoss ?? null,
      gapPct,
      rationale: `Exactitud cercana al azar en entrenamiento (${(trAcc * 100).toFixed(1)}%) y validación (${(vaAcc * 100).toFixed(1)}%). El modelo no separa adecuadamente las clases.`,
      recommendations: [
        'Aumentar capacidad del modelo (más neuronas, capas o árboles).',
        'Añadir indicadores de momentum/volatilidad (RSI, MACD, Bollinger) o lags adicionales.',
        'Ajustar learning rate, cambiar activación a GELU/LeakyReLU o entrenar más épocas.',
      ],
    };
  }

  if (gapPct > gapThreshold || trAcc - vaAcc > 0.12) {
    return {
      status: 'overfitting',
      label: 'Sobreajuste (Overfitting · Alta Varianza)',
      severity: 'alert',
      trainMetricLabel: 'Log-Loss TR',
      valMetricLabel: 'Log-Loss VA',
      trainMetric: trLoss,
      valMetric: vaLoss,
      testMetric: te?.classification?.logLoss ?? null,
      gapPct,
      rationale: `Brecha elevada entre TR (Acc ${(trAcc * 100).toFixed(1)}%, Loss ${trLoss.toFixed(3)}) y VA (Acc ${(vaAcc * 100).toFixed(1)}%, Loss ${vaLoss.toFixed(3)}).`,
      recommendations: [
        'Activar Dropout (0.20–0.40) y aumentar Weight Decay (L2).',
        'Habilitar EarlyStopping sobre la pérdida de validación (VA).',
        'Reducir neuronas por capa o profundidad de árboles y revisar balance de clases.',
      ],
    };
  }

  return {
    status: 'good_fit',
    label: 'Ajuste Óptimo (Generalización Saludable)',
    severity: 'ok',
    trainMetricLabel: 'Log-Loss TR',
    valMetricLabel: 'Log-Loss VA',
    trainMetric: trLoss,
    valMetric: vaLoss,
    testMetric: te?.classification?.logLoss ?? null,
    gapPct,
    rationale: `Buen equilibrio entre entrenamiento (Acc ${(trAcc * 100).toFixed(1)}%) y validación (Acc ${(vaAcc * 100).toFixed(1)}%) con brecha de ${gapPct.toFixed(1)}%.${teAcc !== null ? ` Test (TE): ${(teAcc * 100).toFixed(1)}%.` : ''}`,
    recommendations: [
      'Revisar el umbral de decisión (threshold) optimizado en VA si deseas priorizar precisión o recall.',
      'Inspeccionar la matriz de confusión y el ROC-AUC antes de desplegar señales.',
    ],
  };
}
