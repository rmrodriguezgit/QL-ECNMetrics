import {
  computeDurbinWatson,
  computeOLSFromArrays,
  fCrit,
  fPValue,
  invertMatrix,
  jacobiEigen,
  matmul,
  matVec,
  mean,
  studentTCrit,
  studentTPValue,
  transpose,
} from './stats';
import { CoefficientRow, Dataset, MatrixOLSResult, RegressionResult } from './types';

function sub(n: number): string {
  const digits = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];
  return String(n)
    .split('')
    .map((ch) => digits[Number(ch)] ?? ch)
    .join('');
}

function fmtCoef(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return 'NaN';
  return v.toFixed(digits);
}

/** Determinant of a square matrix via Gaussian elimination with partial pivoting. */
export function computeDeterminant(matrix: number[][]): number {
  const k = matrix.length;
  if (k === 0) return 0;
  const A = matrix.map((r) => [...r]);
  let sign = 1;
  let det = 1;

  for (let i = 0; i < k; i++) {
    let pivotRow = i;
    let maxAbs = Math.abs(A[i][i]);
    for (let r = i + 1; r < k; r++) {
      const val = Math.abs(A[r][i]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-15) return 0;
    if (pivotRow !== i) {
      [A[i], A[pivotRow]] = [A[pivotRow], A[i]];
      sign = -sign;
    }
    const pivot = A[i][i];
    det *= pivot;
    for (let r = i + 1; r < k; r++) {
      const factor = A[r][i] / pivot;
      for (let c = i; c < k; c++) {
        A[r][c] -= factor * A[i][c];
      }
    }
  }
  return sign * det;
}

export interface MatrixOLSOptions {
  includeIntercept?: boolean;
  covariance?: 'classic' | 'HC3';
}

/**
 * Fits the linear regression model Y = X·β + u explicitly via matrix algebra:
 *   β̂ = (X'X)⁻¹ X'Y
 * and returns every intermediate matrix alongside standard econometric inference.
 */
export function computeMatrixOLS(
  dataset: Dataset,
  yCol: string,
  xCols: string[],
  options: MatrixOLSOptions = {}
): MatrixOLSResult {
  const includeIntercept = options.includeIntercept !== false;
  const covariance: 'classic' | 'HC3' = options.covariance === 'HC3' ? 'HC3' : 'classic';

  const cleanX = Array.from(new Set(xCols.map((c) => c.trim()).filter((c) => c && c !== yCol)));
  if (!cleanX.length) {
    throw new Error('Selecciona al menos una variable explicativa (X) distinta de Y.');
  }
  const missingCols = [yCol, ...cleanX].filter((c) => !dataset.numericColumns.includes(c));
  if (missingCols.length > 0) {
    throw new Error(
      `Las columnas ${missingCols.join(', ')} no son numéricas o no existen en la tabla conectada (${dataset.numericColumns.join(', ')}).`
    );
  }

  const validRows = dataset.rows.filter(
    (r) =>
      typeof r[yCol] === 'number' &&
      Number.isFinite(r[yCol]) &&
      cleanX.every((c) => typeof r[c] === 'number' && Number.isFinite(r[c]))
  );
  const droppedRows = dataset.rows.length - validRows.length;

  const yVector = validRows.map((r) => r[yCol] as number);
  const termNames = includeIntercept ? ['Intercepto', ...cleanX] : [...cleanX];
  const xMatrix = validRows.map((r) =>
    includeIntercept
      ? [1, ...cleanX.map((c) => r[c] as number)]
      : cleanX.map((c) => r[c] as number)
  );

  const n = yVector.length;
  const k = termNames.length;
  if (n <= k) {
    throw new Error(
      `Muestra insuficiente para estimar Y = Xβ + u: se requieren más observaciones que parámetros (n = ${n}, k = ${k}).`
    );
  }

  // Core matrix algebra: X'X, X'Y, (X'X)⁻¹, β̂ = (X'X)⁻¹ X'Y
  const XT = transpose(xMatrix);
  const xtx = matmul(XT, xMatrix);
  const xty = matVec(XT, yVector);
  const detXTX = computeDeterminant(xtx);

  let xtxInv: number[][];
  try {
    xtxInv = invertMatrix(xtx);
  } catch {
    throw new Error(
      'La matriz X′X es singular (no invertible): existe colinealidad perfecta o una columna constante. Revisa las variables X.'
    );
  }

  let conditionNumber: number | null = null;
  try {
    const eig = jacobiEigen(xtx);
    const vals = eig.values.map((v) => Math.abs(v));
    const minEig = Math.min(...vals);
    const maxEig = Math.max(...vals);
    conditionNumber = minEig > 1e-15 ? maxEig / minEig : null;
  } catch {
    conditionNumber = null;
  }

  const beta = matVec(xtxInv, xty);
  const fitted = matVec(xMatrix, beta);
  const residuals = yVector.map((yi, i) => yi - fitted[i]);

  // Normal equation check: X'û should be ≈ 0
  const xtu = matVec(XT, residuals);
  const orthogonalityMax = xtu.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

  // Sum of squares
  const src = residuals.reduce((acc, e) => acc + e * e, 0); // û'û
  const yMean = mean(yVector);
  const stc = includeIntercept
    ? yVector.reduce((acc, yi) => acc + (yi - yMean) ** 2, 0)
    : yVector.reduce((acc, yi) => acc + yi * yi, 0); // uncentered TSS when no intercept
  const sec = Math.max(0, stc - src);

  const dfResid = n - k;
  const s2 = src / dfResid;
  const rmse = Math.sqrt(Math.max(0, s2));
  const r2 = stc > 0 ? Math.max(0, Math.min(1, 1 - src / stc)) : 0;
  const adjR2 = includeIntercept
    ? stc > 0
      ? 1 - (src / dfResid) / (stc / Math.max(1, n - 1))
      : 0
    : stc > 0
      ? 1 - (src / dfResid) / (stc / n)
      : 0;

  // Leverage h_ii = x_i'(X'X)⁻¹x_i and trace(H) = k
  const leverage = xMatrix.map((row) => {
    const tmp = matVec(xtxInv, row);
    return row.reduce((acc, val, j) => acc + val * tmp[j], 0);
  });
  const hatTrace = leverage.reduce((acc, h) => acc + h, 0);

  // Covariance matrix of β̂
  let covMatrix: number[][];
  if (covariance === 'HC3') {
    const meat: number[][] = Array.from({ length: k }, () => new Array(k).fill(0));
    for (let i = 0; i < n; i++) {
      const denom = Math.max(0.05, 1 - leverage[i]);
      const wi = (residuals[i] / denom) ** 2;
      for (let a = 0; a < k; a++) {
        for (let b = 0; b < k; b++) {
          meat[a][b] += wi * xMatrix[i][a] * xMatrix[i][b];
        }
      }
    }
    covMatrix = matmul(matmul(xtxInv, meat), xtxInv);
  } else {
    covMatrix = xtxInv.map((row) => row.map((v) => v * s2));
  }

  // VIF when intercept is included and there are >= 2 regressors
  const vifs: (number | undefined)[] = new Array(k).fill(undefined);
  if (includeIntercept && cleanX.length >= 2 && n > k + 1) {
    for (let j = 1; j < k; j++) {
      const yj = xMatrix.map((r) => r[j]);
      const xOther = xMatrix.map((r) => r.filter((_, idx) => idx !== j));
      try {
        const subModel = computeOLSFromArrays(
          yj,
          xOther,
          termNames.filter((_, idx) => idx !== j),
          termNames[j],
          cleanX.filter((_, idx) => idx !== j - 1),
          'classic',
          'multiple_ols',
          false
        );
        vifs[j] = 1 / Math.max(1e-6, 1 - subModel.r2);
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

  const df1 = includeIntercept ? k - 1 : k;
  const fStat = df1 > 0 && src > 0 ? ((stc - src) / df1) / (src / dfResid) : null;
  const fPValueVal = fStat !== null ? fPValue(Math.max(0, fStat), df1, dfResid) : null;
  const fCritVal = df1 > 0 ? fCrit(0.05, df1, dfResid) : null;
  const logLik = -0.5 * n * (Math.log(2 * Math.PI) + 1 + Math.log(Math.max(1e-12, src / n)));
  const aic = 2 * k - 2 * logLik;
  const bic = k * Math.log(n) - 2 * logLik;

  const rhsPop = includeIntercept
    ? ['β₀', ...cleanX.map((c, i) => `β${sub(i + 1)}·${c}`)].join(' + ')
    : cleanX.map((c, i) => `β${sub(i + 1)}·${c}`).join(' + ');
  const formulaPopulation = `${yCol} = ${rhsPop} + u`;

  const fitParts = coefficients.map((c, i) => {
    const val = c.estimate;
    const absStr = fmtCoef(Math.abs(val), 4);
    const label = c.term === 'Intercepto' ? absStr : `${absStr}·${c.term}`;
    if (i === 0) return val < 0 ? `−${label}` : label;
    return val >= 0 ? ` + ${label}` : ` − ${label}`;
  });
  const formulaFitted = `ŷ (${yCol}) = ${fitParts.join('')}`;

  const notes: string[] = [];
  if (!includeIntercept) {
    notes.push('Modelo sin intercepto (regresión por el origen): R² y STC se calculan sin centrar (Y′Y).');
  }
  if (droppedRows > 0) {
    notes.push(
      droppedRows === 1
        ? 'Se omitió 1 observación con valores faltantes (NA) en X o Y.'
        : `Se omitieron ${droppedRows} observaciones con valores faltantes (NA) en X o Y.`
    );
  }
  if (conditionNumber !== null && conditionNumber > 1000) {
    notes.push(
      `Número de condición elevado (κ = ${conditionNumber.toExponential(2)}): posible multicolinealidad fuerte o escalas muy dispares en X.`
    );
  }

  const model: RegressionResult = {
    kind: cleanX.length === 1 ? 'ols' : 'multiple_ols',
    yCol,
    xCols: cleanX,
    covariance: covariance === 'HC3' ? 'HC3 (matricial)' : 'Clásica (matricial)',
    n,
    k,
    dfResid,
    coefficients,
    r2,
    adjR2,
    fStat,
    fPValue: fPValueVal,
    rmse,
    ssr: src,
    sst: stc,
    aic,
    bic,
    durbinWatson: computeDurbinWatson(residuals),
    logLik,
    residuals,
    fitted,
    actual: yVector,
    xMatrix,
    leverage,
    covMatrix,
    xtxInv,
    formulaPopulation,
    formulaFitted,
    notes: notes.length ? notes : undefined,
  };

  return {
    model,
    includeIntercept,
    termNames,
    n,
    k,
    droppedRows,
    yVector,
    xMatrix,
    xtx,
    xty,
    xtxInv,
    beta,
    covMatrix,
    detXTX,
    conditionNumber,
    s2,
    src,
    sec,
    stc,
    orthogonalityMax,
    hatTrace,
    tCrit,
    fCrit: fCritVal,
    dfModel: df1,
  };
}
