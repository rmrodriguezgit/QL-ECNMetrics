import {
  chi2Crit,
  chi2PValue,
  fCrit,
  fPValue,
  invertMatrix,
  matmul,
  matVec,
  mean,
  studentTCrit,
  transpose,
} from './stats';
import {
  PredictBreakdownRow,
  PredictResult,
  PredictSamplePoint,
  RegressionResult,
  WaldTestResult,
} from './types';

function normName(s: string): string {
  return s
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .trim();
}

/**
 * Reconstructs Var(β̂) and (X'X)⁻¹ when a connected model did not already store them
 * (e.g., standard OLS / multiple_ols / 2SLS / Huber).
 */
export function ensureModelMatrices(model: RegressionResult): {
  covMatrix: number[][];
  xtxInv: number[][] | null;
} {
  const k = model.coefficients.length;
  let xtxInv: number[][] | null = model.xtxInv ?? null;
  if (!xtxInv && model.xMatrix && model.xMatrix.length > 0) {
    try {
      const XT = transpose(model.xMatrix);
      xtxInv = invertMatrix(matmul(XT, model.xMatrix));
    } catch {
      xtxInv = null;
    }
  }

  if (model.covMatrix && model.covMatrix.length === k) {
    return { covMatrix: model.covMatrix, xtxInv };
  }

  if (xtxInv && model.xMatrix && model.xMatrix.length === model.residuals.length) {
    const isHC3 = model.covariance.toUpperCase().includes('HC3');
    if (isHC3) {
      const meat: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
      for (let i = 0; i < model.n; i++) {
        const h = model.leverage?.[i] ?? 0;
        const denom = Math.max(0.05, 1 - h);
        const wi = (model.residuals[i] / denom) ** 2;
        const row = model.xMatrix[i];
        for (let a = 0; a < k; a++) {
          for (let b = 0; b < k; b++) {
            meat[a][b] += wi * row[a] * row[b];
          }
        }
      }
      return { covMatrix: matmul(matmul(xtxInv, meat), xtxInv), xtxInv };
    }
    const s2 = model.dfResid > 0 ? model.ssr / model.dfResid : model.rmse ** 2;
    return { covMatrix: xtxInv.map((row) => row.map((v) => v * s2)), xtxInv };
  }

  // Diagonal fallback if no design matrix is available (e.g. legacy mock)
  const diag = Array.from({ length: k }, (_, i) =>
    Array.from({ length: k }, (_, j) => (i === j ? model.coefficients[i].stdError ** 2 : 0))
  );
  return { covMatrix: diag, xtxInv };
}

function parseLinearSide(expr: string, termNames: string[]): { coeffs: number[]; constant: number } {
  const k = termNames.length;
  const coeffs = new Array(k).fill(0);
  let constant = 0;

  // Normalize unicode minus and remove spaces around *
  const clean = expr
    .replace(/[−–—]/g, '-')
    .replace(/\s+/g, '');
  if (!clean) return { coeffs, constant };

  // Split into signed terms keeping + / -
  const tokens = clean.match(/[+-]?[^+-]+/g) ?? [];
  for (const tok of tokens) {
    // Check explicit numeric constant
    if (/^[+-]?(\d+\.?\d*|\.\d+)$/.test(tok)) {
      constant += Number(tok);
      continue;
    }

    // Match optional scalar factor * variable name: e.g. -2.5*educ, +educ, -educ, 0.5x1
    let scalar = 1;
    let varToken = tok;
    const multMatch = tok.match(/^([+-]?(?:\d+\.?\d*|\.\d+))\*?(.*)$/);
    if (multMatch && multMatch[2]) {
      scalar = Number(multMatch[1]);
      varToken = multMatch[2];
    } else if (tok.startsWith('-')) {
      scalar = -1;
      varToken = tok.slice(1);
    } else if (tok.startsWith('+')) {
      scalar = 1;
      varToken = tok.slice(1);
    }

    if (!Number.isFinite(scalar)) {
      throw new Error(`Coeficiente inválido en la restricción: "${tok}".`);
    }

    const nv = normName(varToken);
    let idx = termNames.findIndex((t) => normName(t) === nv);
    if (idx === -1 && (nv === 'const' || nv === 'b0' || nv === 'beta0' || nv === 'intercept' || nv === 'intercepto')) {
      idx = termNames.findIndex((t) => normName(t) === 'intercepto');
    }
    if (idx === -1) {
      const bMatch = nv.match(/^(?:b|beta)(\d+)$/);
      if (bMatch) {
        const bIdx = Number(bMatch[1]);
        const hasIntercept = normName(termNames[0] ?? '') === 'intercepto';
        if (hasIntercept && bIdx >= 0 && bIdx < k) idx = bIdx;
        else if (!hasIntercept && bIdx >= 1 && bIdx <= k) idx = bIdx - 1;
      }
    }
    if (idx === -1) {
      throw new Error(
        `Variable desconocida "${varToken}" en la restricción de Wald. Variables disponibles: ${termNames.join(', ')}.`
      );
    }
    coeffs[idx] += scalar;
  }

  return { coeffs, constant };
}

/**
 * Parses linear hypothesis strings separated by `;` or newline into R·β = q.
 * Empty string defaults to testing joint significance of all slope coefficients.
 */
export function parseLinearRestrictions(
  raw: string,
  termNames: string[]
): { R: number[][]; q: number[]; labels: string[]; isJointDefault: boolean } {
  const k = termNames.length;
  const lines = raw
    .split(/[;\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);

  if (lines.length === 0) {
    const hasIntercept = normName(termNames[0] ?? '') === 'intercepto';
    const startIdx = hasIntercept ? 1 : 0;
    const R: number[][] = [];
    const q: number[] = [];
    const labels: string[] = [];
    for (let j = startIdx; j < k; j++) {
      const row = new Array(k).fill(0);
      row[j] = 1;
      R.push(row);
      q.push(0);
      labels.push(`${termNames[j]} = 0`);
    }
    if (!R.length) {
      throw new Error('El modelo no tiene pendientes sobre las cuales aplicar el Wald Test.');
    }
    return { R, q, labels, isJointDefault: true };
  }

  const R: number[][] = [];
  const q: number[] = [];
  const labels: string[] = [];

  for (const line of lines) {
    const parts = line.split('=');
    if (parts.length !== 2) {
      throw new Error(
        `Formato inválido en "${line}". Usa una igualdad como "ingreso = 0.7", "x1 = x2" o "x1 + x2 = 1".`
      );
    }
    const lhs = parseLinearSide(parts[0], termNames);
    const rhs = parseLinearSide(parts[1], termNames);
    const row = lhs.coeffs.map((v, j) => v - rhs.coeffs[j]);
    const qVal = rhs.constant - lhs.constant;
    if (row.every((v) => Math.abs(v) < 1e-12)) {
      throw new Error(`La restricción "${line}" no involucra ningún parámetro del modelo.`);
    }
    R.push(row);
    q.push(qVal);
    labels.push(line);
  }

  return { R, q, labels, isJointDefault: false };
}

/**
 * Computes the matrix Wald test for linear hypotheses H₀: R·β = q:
 *   W = (Rβ̂ − q)′ [R Var(β̂) R′]⁻¹ (Rβ̂ − q)  ~  χ²(m)
 *   F = W / m  ~  F(m, n − k)
 */
export function computeWaldTest(
  model: RegressionResult,
  modelLabel: string,
  rawRestrictions = '',
  alpha = 0.05
): WaldTestResult {
  const termNames = model.coefficients.map((c) => c.term);
  const beta = model.coefficients.map((c) => c.estimate);
  const { R, q, labels, isJointDefault } = parseLinearRestrictions(rawRestrictions, termNames);
  const m = R.length;
  const { covMatrix } = ensureModelMatrices(model);

  const rb = matVec(R, beta);
  const rbMinusQ = rb.map((v, i) => v - q[i]);
  const RT = transpose(R);
  const rVarRt = matmul(matmul(R, covMatrix), RT);

  let rVarRtInv: number[][];
  try {
    rVarRtInv = invertMatrix(rVarRt);
  } catch {
    throw new Error(
      'La matriz R·Var(β̂)·R′ no es invertible. Asegúrate de que las restricciones sean linealmente independientes.'
    );
  }

  const tmp = matVec(rVarRtInv, rbMinusQ);
  const waldChi2 = Math.max(0, rbMinusQ.reduce((acc, v, i) => acc + v * tmp[i], 0));
  const safeAlpha = alpha > 0 && alpha < 1 ? alpha : 0.05;
  const cCrit = chi2Crit(safeAlpha, m);
  const cP = chi2PValue(waldChi2, m);
  const rejectChi2 = waldChi2 > cCrit;

  const dfResid = Math.max(1, model.dfResid);
  const fStat = waldChi2 / m;
  const fCritVal = fCrit(safeAlpha, m, dfResid);
  const fP = fPValue(fStat, m, dfResid);
  const rejectF = fStat > fCritVal;

  const pct = Math.round(safeAlpha * 100);
  const interpretation = rejectF
    ? `Con un nivel de significancia del ${pct} %, se rechaza H₀ (${labels.join('; ')}): existe evidencia estadística conjunta en contra de las restricciones (W = ${waldChi2.toFixed(3)}, p(χ²) = ${cP < 0.0001 ? '<0.0001' : cP.toFixed(4)}; F = ${fStat.toFixed(3)}, p(F) = ${fP < 0.0001 ? '<0.0001' : fP.toFixed(4)}).`
    : `Con un nivel de significancia del ${pct} %, no se rechaza H₀ (${labels.join('; ')}): los datos son compatibles con las restricciones lineales impuestas (W = ${waldChi2.toFixed(3)}, p(χ²) = ${cP < 0.0001 ? '<0.0001' : cP.toFixed(4)}; F = ${fStat.toFixed(3)}, p(F) = ${fP < 0.0001 ? '<0.0001' : fP.toFixed(4)}).`;

  return {
    modelLabel,
    yCol: model.yCol,
    termNames,
    restrictionsRaw: labels,
    isJointDefault,
    R,
    q,
    rbMinusQ,
    rVarRt,
    m,
    n: model.n,
    k: model.k,
    dfResid,
    alpha: safeAlpha,
    waldChi2,
    chi2Crit: cCrit,
    chi2PValue: cP,
    rejectChi2,
    fStat,
    fCrit: fCritVal,
    fPValue: fP,
    rejectF,
    covariance: model.covariance,
    interpretation,
  };
}

/**
 * Computes point prediction ŷ₀ = x₀′β̂ with both:
 *   - Confidence interval for E[Y | x₀]: ŷ₀ ± t · √(x₀′ Var(β̂) x₀)
 *   - Prediction interval for an individual Y₀: ŷ₀ ± t · √(s² + x₀′ Var(β̂) x₀)
 */
export function computePrediction(
  model: RegressionResult,
  modelLabel: string,
  rawValues = '',
  level = 0.95
): PredictResult {
  const termNames = model.coefficients.map((c) => c.term);
  const hasIntercept = normName(termNames[0] ?? '') === 'intercepto';
  const regressorCols = hasIntercept ? termNames.slice(1) : termNames;
  const beta = model.coefficients.map((c) => c.estimate);
  const { covMatrix, xtxInv } = ensureModelMatrices(model);

  // Sample stats per regressor for defaults and extrapolation detection
  const sampleStats = regressorCols.map((col, idx) => {
    const matIdx = hasIntercept ? idx + 1 : idx;
    const vals =
      model.xMatrix?.map((r) => r[matIdx]).filter((v): v is number => typeof v === 'number' && Number.isFinite(v)) ?? [];
    if (!vals.length) {
      return { col, min: null as number | null, mean: 0, max: null as number | null };
    }
    return {
      col,
      min: Math.min(...vals),
      mean: mean(vals),
      max: Math.max(...vals),
    };
  });

  // Parse user input: either "col1=val1, col2=val2" or positional "val1, val2"
  const assigned = new Map<string, number>();
  const trimmed = rawValues.trim();
  if (trimmed) {
    const items = trimmed
      .split(/[,\n;]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    const usesKeyVal = items.some((it) => it.includes('='));
    if (usesKeyVal) {
      for (const it of items) {
        const [kRaw, vRaw] = it.split('=').map((s) => s.trim());
        const num = Number(vRaw);
        if (!Number.isFinite(num)) {
          throw new Error(`Valor numérico inválido para "${kRaw}": "${vRaw}".`);
        }
        const match = regressorCols.find((c) => normName(c) === normName(kRaw));
        if (!match) {
          throw new Error(
            `Variable desconocida "${kRaw}" en predicción. Regresores disponibles: ${regressorCols.join(', ')}.`
          );
        }
        assigned.set(match, num);
      }
    } else {
      items.forEach((it, idx) => {
        if (idx >= regressorCols.length) return;
        const num = Number(it);
        if (!Number.isFinite(num)) {
          throw new Error(`Valor numérico inválido en posición ${idx + 1}: "${it}".`);
        }
        assigned.set(regressorCols[idx], num);
      });
    }
  }

  const x0Vector: number[] = [];
  const breakdown: PredictBreakdownRow[] = [];

  if (hasIntercept) {
    x0Vector.push(1);
    breakdown.push({
      term: 'Intercepto',
      value: 1,
      coef: beta[0],
      contribution: beta[0],
      sampleMin: 1,
      sampleMean: 1,
      sampleMax: 1,
      isDefaultMean: false,
      extrapolated: false,
    });
  }

  let hasExtrapolation = false;
  regressorCols.forEach((col, idx) => {
    const st = sampleStats[idx];
    const hasCustom = assigned.has(col);
    const val = hasCustom ? assigned.get(col)! : st.mean;
    const extrapolated =
      st.min !== null && st.max !== null ? val < st.min - 1e-9 || val > st.max + 1e-9 : false;
    if (extrapolated) hasExtrapolation = true;
    const coef = beta[hasIntercept ? idx + 1 : idx];
    x0Vector.push(val);
    breakdown.push({
      term: col,
      value: val,
      coef,
      contribution: val * coef,
      sampleMin: st.min,
      sampleMean: st.mean,
      sampleMax: st.max,
      isDefaultMean: !hasCustom,
      extrapolated,
    });
  });

  const yHat = x0Vector.reduce((acc, v, j) => acc + v * beta[j], 0);
  const vX0 = matVec(covMatrix, x0Vector);
  const varMean = Math.max(0, x0Vector.reduce((acc, v, j) => acc + v * vX0[j], 0));
  const seMean = Math.sqrt(varMean);
  const dfResid = Math.max(1, model.dfResid);
  const s2 = model.ssr / dfResid;
  const sePred = Math.sqrt(Math.max(0, s2 + varMean));

  const safeLevel = level > 0.5 && level < 1 ? level : 0.95;
  const tCritVal = studentTCrit(1 - safeLevel, dfResid);
  const ciLow = yHat - tCritVal * seMean;
  const ciHigh = yHat + tCritVal * seMean;
  const piLow = yHat - tCritVal * sePred;
  const piHigh = yHat + tCritVal * sePred;

  let leverage0: number | null = null;
  let maxSampleLeverage: number | null = null;
  if (xtxInv) {
    const invX0 = matVec(xtxInv, x0Vector);
    leverage0 = Math.max(0, x0Vector.reduce((acc, v, j) => acc + v * invX0[j], 0));
  }
  if (model.leverage && model.leverage.length > 0) {
    maxSampleLeverage = Math.max(...model.leverage);
    if (leverage0 !== null && leverage0 > maxSampleLeverage * 1.05) {
      hasExtrapolation = true;
    }
  }

  const evalParts = breakdown.map((b, i) => {
    const valStr = `${b.coef.toFixed(4)}·(${Number(b.value.toFixed(4))})`;
    if (i === 0) return valStr;
    return b.coef >= 0 ? ` + ${valStr}` : ` − ${Math.abs(b.coef).toFixed(4)}·(${Number(b.value.toFixed(4))})`;
  });
  const formulaEvaluated = `ŷ₀ = ${evalParts.join('')} = ${yHat.toFixed(4)}`;

  const pct = Math.round(safeLevel * 100);
  const interpretation = `Para el escenario x₀ indicado, el valor predicho de ${model.yCol} es ŷ₀ = ${yHat.toFixed(4)}. El IC al ${pct} % para el promedio esperado E[Y|x₀] es [${ciLow.toFixed(4)}, ${ciHigh.toFixed(4)}], y el intervalo de predicción individual (más amplio por incorporar s² = ${s2.toFixed(4)}) es [${piLow.toFixed(4)}, ${piHigh.toFixed(4)}].${
    hasExtrapolation
      ? ' Atención: al menos un valor cae fuera del rango muestral o excede el apalancamiento máximo observado (posible extrapolación).'
      : ' El punto se encuentra dentro del soporte muestral observado (interpolación).'
  }`;

  // Sample observations with exact CI (mean) and PI (individual) bands sorted along fitted ŷ
  const rawPoints: PredictSamplePoint[] = model.fitted.map((fitVal, i) => {
    const actVal = model.actual[i] ?? fitVal;
    let varI = s2 / Math.max(1, model.n);
    if (model.xMatrix && model.xMatrix[i]) {
      const xi = model.xMatrix[i];
      const vXi = matVec(covMatrix, xi);
      varI = Math.max(0, xi.reduce((acc, val, j) => acc + val * vXi[j], 0));
    } else if (model.leverage && typeof model.leverage[i] === 'number') {
      varI = Math.max(0, s2 * model.leverage[i]);
    }
    const seMi = Math.sqrt(varI);
    const sePi = Math.sqrt(Math.max(0, s2 + varI));
    return {
      fitted: fitVal,
      actual: actVal,
      ciLow: fitVal - tCritVal * seMi,
      ciHigh: fitVal + tCritVal * seMi,
      piLow: fitVal - tCritVal * sePi,
      piHigh: fitVal + tCritVal * sePi,
    };
  });
  rawPoints.sort((a, b) => a.fitted - b.fitted);

  return {
    modelLabel,
    yCol: model.yCol,
    includeIntercept: hasIntercept,
    level: safeLevel,
    tCrit: tCritVal,
    dfResid,
    yHat,
    seMean,
    sePred,
    ciLow,
    ciHigh,
    piLow,
    piHigh,
    s2,
    leverage0,
    maxSampleLeverage,
    hasExtrapolation,
    x0Vector,
    termNames,
    breakdown,
    samplePoints: rawPoints,
    formulaEvaluated,
    interpretation,
  };
}
