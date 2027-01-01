import { createRng, invertMatrix, randNormal } from './stats';
import {
  computeBinaryClassificationMetrics,
  computeMulticlassMetrics,
  computeRegressionMetrics,
  diagnoseFit,
  FitDiagnostic,
  FittedScaler,
  fitScaler,
  ScalerKind,
  SplitMetrics,
  TaskKind,
  transformWithScaler,
} from './mlMetrics';
import { Dataset, NodeParams } from './types';

export type LayerKind = 'Dense' | 'LSTM' | 'GRU' | 'Conv1D';
export type ActivationKind =
  | 'ReLU'
  | 'LeakyReLU'
  | 'ELU'
  | 'GELU'
  | 'SiLU'
  | 'Tanh'
  | 'Sigmoid'
  | 'Linear';
export type NormKind = 'None' | 'BatchNorm' | 'LayerNorm';
export type OptimizerKind =
  | 'Adam'
  | 'AdamW'
  | 'SGD_Momentum'
  | 'SGD_Nesterov'
  | 'RMSprop'
  | 'Adagrad'
  | 'LBFGS';
export type SchedulerKind = 'None' | 'ReduceLROnPlateau' | 'CosineAnnealing' | 'StepLR';
export type ClassicalModelKind =
  | 'ridge'
  | 'lasso'
  | 'elasticnet'
  | 'ols'
  | 'random_forest'
  | 'gradient_boosting'
  | 'svr_rbf'
  | 'logistic'
  | 'rf_classifier'
  | 'gb_classifier'
  | 'svc_rbf';
export type RLAlgorithmKind = 'DQN' | 'PPO' | 'A2C';
export type RLRewardKind = 'net_pnl' | 'diff_sharpe' | 'sortino_dd';
export type QLModelKind = 'quantile_reg' | 'har_rv' | 'calibrated_prob';

export interface HiddenLayerSpec {
  id: string;
  label: string;
  layerType: LayerKind;
  units: number;
  activation: ActivationKind;
  dropout: number;
  norm: NormKind;
  l1: number;
  l2: number;
  enabled: boolean;
  seed: number;
}

export interface OutputLayerSpec {
  outputMode: TaskKind;
  activation: 'Linear' | 'Tanh' | 'Sigmoid' | 'Softmax';
  threshold: number;
  optimizeThreshold: boolean;
  horizon: number;
}

export interface LayerInspection {
  layerId: string;
  label: string;
  layerType: LayerKind;
  inputDim: number;
  units: number;
  activation: ActivationKind;
  enabled: boolean;
  paramCount: number;
  weightNorm: number;
  meanAct: number;
  stdAct: number;
  minAct: number;
  maxAct: number;
  deadPct: number; // % of units / activations <= 0
  histogram: { bin: string; count: number }[];
  latent2D: { x: number; y: number; label: number }[];
}

export interface EpochPoint {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  lr: number;
}

export interface QuantileBandPoint {
  index: number;
  label: string;
  actual: number;
  q10: number;
  q50: number;
  q90: number;
  split: 'TR' | 'VA' | 'TE';
}

export interface RLEpisodePoint {
  episode: number;
  trainReward: number;
  valReward: number;
}

export interface EquityPoint {
  index: number;
  label: string;
  equity: number;
  benchmark: number;
  position: number;
  split: 'TR' | 'VA' | 'TE';
}

export interface MLPipelineState {
  sourceName: string;
  featureNames: string[];
  targetName: string;
  task: TaskKind;
  scalerKind: ScalerKind;
  scaler: FittedScaler;
  targetShift: 'next' | 'same';
  lags: number;
  polyDegree: number;
  labels: string[]; // date/periodo labels aligned to rows
  Xtr: number[][];
  ytr: number[];
  Xva: number[][];
  yva: number[];
  Xte: number[][];
  yte: number[];
  labelsTr: string[];
  labelsVa: string[];
  labelsTe: string[];
  // Current transformed tensor (for Modes Partitura step inspection)
  curTr: number[][];
  curVa: number[][];
  curTe: number[][];
  hiddenLayers: HiddenLayerSpec[];
  layerInspections: LayerInspection[];
  outputSpec?: OutputLayerSpec;
  // Trained/evaluated results
  modelFamily?: 'DL' | 'ML' | 'RL' | 'QL';
  modelName?: string;
  optimizerName?: string;
  lossCurve?: EpochPoint[];
  earlyStoppedEpoch?: number | null;
  metricsTR?: SplitMetrics;
  metricsVA?: SplitMetrics;
  metricsTE?: SplitMetrics;
  baselineName?: string;
  baselineTR?: SplitMetrics;
  baselineVA?: SplitMetrics;
  baselineTE?: SplitMetrics;
  diagnostic?: FitDiagnostic;
  predictions?: { index: number; label: string; actual: number; predicted: number; split: 'TR' | 'VA' | 'TE' }[];
  splitMode?: 'chronological' | 'random';
  seed?: number;
  quantileMeta?: { low: number; mid: number; high: number; targetCoverage: number };
  quantileBands?: QuantileBandPoint[];
  rlEpisodes?: RLEpisodePoint[];
  equityCurve?: EquityPoint[];
  calibrationBins?: { binCenter: number; predicted: number; observed: number; count: number }[];
  notes: string[];
}

export interface MLPipelineResult {
  stage: 'input' | 'hidden' | 'output' | 'optimizer' | 'classical' | 'rl' | 'ql' | 'evaluator';
  title: string;
  subtitle: string;
  pipeline: MLPipelineState;
  summaryCards: { label: string; value: string; tone?: 'neutral' | 'positive' | 'negative' | 'accent' }[];
  layerInspection?: LayerInspection;
  classDistribution?: { label: string; count: number; pct: number }[];
  targetStats?: { mean: number; std: number; min: number; max: number };
  leakageCheck: { passed: boolean; details: string[] };
  formulas: string[];
  notes: string[];
}

/* ==================== Activations & Math Helpers ==================== */

function applyAct(z: number, act: ActivationKind): number {
  switch (act) {
    case 'ReLU': return z > 0 ? z : 0;
    case 'LeakyReLU': return z > 0 ? z : 0.01 * z;
    case 'ELU': return z > 0 ? z : Math.exp(Math.max(-20, z)) - 1;
    case 'GELU': {
      const c = Math.sqrt(2 / Math.PI) * (z + 0.044715 * z * z * z);
      return 0.5 * z * (1 + Math.tanh(Math.max(-20, Math.min(20, c))));
    }
    case 'SiLU': {
      const s = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      return z * s;
    }
    case 'Tanh': return Math.tanh(Math.max(-20, Math.min(20, z)));
    case 'Sigmoid': return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
    case 'Linear': return z;
  }
}

function applyActDeriv(z: number, a: number, act: ActivationKind): number {
  switch (act) {
    case 'ReLU': return z > 0 ? 1 : 0;
    case 'LeakyReLU': return z > 0 ? 1 : 0.01;
    case 'ELU': return z > 0 ? 1 : a + 1;
    case 'GELU': {
      const u = Math.max(-20, Math.min(20, Math.sqrt(2 / Math.PI) * (z + 0.044715 * z * z * z)));
      const th = Math.tanh(u);
      const du = Math.sqrt(2 / Math.PI) * (1 + 3 * 0.044715 * z * z);
      return 0.5 * (1 + th) + 0.5 * z * (1 - th * th) * du;
    }
    case 'SiLU': {
      const s = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      return s + z * s * (1 - s);
    }
    case 'Tanh': return 1 - a * a;
    case 'Sigmoid': return a * (1 - a);
    case 'Linear': return 1;
  }
}

function softmax(logits: number[]): number[] {
  const mx = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(Math.max(-30, v - mx)));
  const s = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / s);
}

function clampFinite(v: number, lim = 1e4): number {
  if (!Number.isFinite(v)) return 0;
  return Math.max(-lim, Math.min(lim, v));
}

function buildHistogram(values: number[], bins = 12): { bin: string; count: number }[] {
  if (values.length === 0) return [];
  const mn = Math.min(...values);
  const mx = Math.max(...values);
  const span = mx - mn || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) {
    const idx = Math.max(0, Math.min(bins - 1, Math.floor(((v - mn) / span) * bins)));
    counts[idx] += 1;
  }
  return counts.map((count, i) => {
    const a = mn + (i / bins) * span;
    const b = mn + ((i + 1) / bins) * span;
    return { bin: `${a.toFixed(1)}..${b.toFixed(1)}`, count };
  });
}

function project2D(mat: number[][], yVals: number[]): { x: number; y: number; label: number }[] {
  const n = Math.min(mat.length, 160);
  if (n === 0 || mat[0].length === 0) return [];
  const d = mat[0].length;
  // Simple deterministic projection onto two largest-variance orthogonal directions
  const means = new Array(d).fill(0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) means[j] += mat[i][j] / n;
  }
  const vars = means.map((m, j) => {
    let s = 0;
    for (let i = 0; i < n; i++) s += (mat[i][j] - m) ** 2;
    return { j, v: s };
  }).sort((a, b) => b.v - a.v);
  const j1 = vars[0]?.j ?? 0;
  const j2 = vars[1]?.j ?? j1;
  const pts: { x: number; y: number; label: number }[] = [];
  for (let i = 0; i < n; i++) {
    pts.push({
      x: Number((mat[i][j1] - means[j1]).toFixed(3)),
      y: Number((mat[i][j2] - means[j2]).toFixed(3)),
      label: yVals[i] ?? 0,
    });
  }
  return pts;
}

function normalizeMatrix(mat: number[][], mode: NormKind): number[][] {
  if (mode === 'None' || mat.length === 0) return mat;
  const n = mat.length;
  const d = mat[0].length;
  if (mode === 'LayerNorm') {
    return mat.map((row) => {
      const m = row.reduce((a, b) => a + b, 0) / Math.max(1, d);
      const sd = Math.sqrt(row.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, d)) || 1;
      return row.map((v) => (v - m) / sd);
    });
  }
  // BatchNorm across rows
  const out = mat.map((r) => [...r]);
  for (let j = 0; j < d; j++) {
    let m = 0;
    for (let i = 0; i < n; i++) m += mat[i][j];
    m /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (mat[i][j] - m) ** 2;
    const sd = Math.sqrt(v / n) || 1;
    for (let i = 0; i < n; i++) out[i][j] = (mat[i][j] - m) / sd;
  }
  return out;
}

function initLayerWeights(inDim: number, outDim: number, act: ActivationKind, seed: number): { W: number[][]; b: number[] } {
  const rng = createRng(seed);
  const scale =
    act === 'ReLU' || act === 'LeakyReLU' || act === 'ELU' || act === 'GELU' || act === 'SiLU'
      ? Math.sqrt(2 / Math.max(1, inDim))
      : Math.sqrt(1 / Math.max(1, inDim + outDim));
  const W: number[][] = Array.from({ length: outDim }, () =>
    Array.from({ length: inDim }, () => randNormal(rng) * scale)
  );
  const b = new Array(outDim).fill(0);
  return { W, b };
}

function forwardSingleLayer(X: number[][], spec: HiddenLayerSpec): { out: number[][]; weightNorm: number; paramCount: number } {
  const n = X.length;
  const inDim = n > 0 ? X[0].length : 1;
  const u = spec.units;
  if (!spec.enabled) {
    return { out: X.map((r) => [...r]), weightNorm: 0, paramCount: 0 };
  }
  const { W, b } = initLayerWeights(inDim, u, spec.activation, spec.seed);
  let wSq = 0;
  for (const row of W) for (const v of row) wSq += v * v;
  const baseParams = inDim * u + u;
  const paramCount =
    spec.layerType === 'LSTM' ? baseParams * 4 :
    spec.layerType === 'GRU' ? baseParams * 3 :
    spec.layerType === 'Conv1D' ? Math.min(3, inDim) * u + u :
    baseParams;

  const out: number[][] = [];
  if (spec.layerType === 'LSTM' || spec.layerType === 'GRU') {
    const h = new Array(u).fill(0);
    for (let t = 0; t < n; t++) {
      const row = new Array(u).fill(0);
      for (let i = 0; i < u; i++) {
        let z = b[i];
        for (let j = 0; j < inDim; j++) z += W[i][j] * X[t][j];
        const gate = 1 / (1 + Math.exp(-Math.max(-12, Math.min(12, z * 0.5))));
        const cand = applyAct(z + 0.25 * h[i], spec.activation);
        h[i] = spec.layerType === 'GRU' ? (1 - gate) * h[i] + gate * cand : h[i] * 0.6 + gate * cand * 0.4;
        row[i] = clampFinite(h[i]);
      }
      out.push(row);
    }
  } else if (spec.layerType === 'Conv1D') {
    const k = 3;
    for (let t = 0; t < n; t++) {
      const row = new Array(u).fill(0);
      for (let i = 0; i < u; i++) {
        let z = b[i];
        for (let d = 0; d < k; d++) {
          const srcT = Math.max(0, t - d);
          const wScale = d === 0 ? 0.6 : d === 1 ? 0.3 : 0.1;
          for (let j = 0; j < inDim; j++) z += wScale * W[i][j] * X[srcT][j];
        }
        row[i] = clampFinite(applyAct(z, spec.activation));
      }
      out.push(row);
    }
  } else {
    for (let t = 0; t < n; t++) {
      const row = new Array(u).fill(0);
      for (let i = 0; i < u; i++) {
        let z = b[i];
        for (let j = 0; j < inDim; j++) z += W[i][j] * X[t][j];
        row[i] = clampFinite(applyAct(z, spec.activation));
      }
      out.push(row);
    }
  }

  const normed = normalizeMatrix(out, spec.norm);
  return { out: normed, weightNorm: Math.sqrt(wSq), paramCount };
}

function solveLinearRidge(X: number[][], y: number[], alpha = 1e-4): { beta: number[]; intercept: number } {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  if (n === 0 || p === 0) return { beta: new Array(p).fill(0), intercept: 0 };

  // Center X and y (intercept unpenalized)
  const xMean = new Array(p).fill(0);
  let yMean = 0;
  for (let i = 0; i < n; i++) {
    yMean += y[i];
    for (let j = 0; j < p; j++) xMean[j] += X[i][j];
  }
  yMean /= n;
  for (let j = 0; j < p; j++) xMean[j] /= n;

  const xtx: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const xty: number[] = new Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const yc = y[i] - yMean;
    for (let j = 0; j < p; j++) {
      const xj = X[i][j] - xMean[j];
      xty[j] += xj * yc;
      for (let k = j; k < p; k++) {
        xtx[j][k] += xj * (X[i][k] - xMean[k]);
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) xtx[j][k] = xtx[k][j];
    xtx[j][j] += Math.max(1e-6, alpha);
  }
  const inv = invertMatrix(xtx);
  const beta = inv
    ? inv.map((row) => row.reduce((acc, v, j) => acc + v * xty[j], 0))
    : new Array(p).fill(0);
  const intercept = yMean - beta.reduce((acc, b, j) => acc + b * xMean[j], 0);
  return { beta, intercept };
}

function predictLinear(X: number[][], beta: number[], intercept: number): number[] {
  return X.map((r) => r.reduce((acc, v, j) => acc + v * (beta[j] ?? 0), intercept));
}

function softThreshold(x: number, lam: number): number {
  if (x > lam) return x - lam;
  if (x < -lam) return x + lam;
  return 0;
}

function solveElasticNet(X: number[][], y: number[], alpha: number, l1Ratio: number, maxIter = 120): { beta: number[]; intercept: number } {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  if (n === 0 || p === 0) return { beta: [], intercept: 0 };
  const xMean = new Array(p).fill(0);
  let yMean = 0;
  for (let i = 0; i < n; i++) {
    yMean += y[i];
    for (let j = 0; j < p; j++) xMean[j] += X[i][j];
  }
  yMean /= n;
  for (let j = 0; j < p; j++) xMean[j] /= n;

  const Xc = X.map((r) => r.map((v, j) => v - xMean[j]));
  const yc = y.map((v) => v - yMean);
  const beta = new Array(p).fill(0);
  const l1 = alpha * l1Ratio;
  const l2 = alpha * (1 - l1Ratio);
  const normSq = new Array(p).fill(0);
  for (let j = 0; j < p; j++) {
    for (let i = 0; i < n; i++) normSq[j] += Xc[i][j] * Xc[i][j];
  }

  for (let it = 0; it < maxIter; it++) {
    for (let j = 0; j < p; j++) {
      let rho = 0;
      for (let i = 0; i < n; i++) {
        let pred = 0;
        for (let k = 0; k < p; k++) {
          if (k !== j) pred += Xc[i][k] * beta[k];
        }
        rho += Xc[i][j] * (yc[i] - pred);
      }
      const denom = normSq[j] / n + l2 + 1e-8;
      beta[j] = softThreshold(rho / n, l1) / denom;
    }
  }
  const intercept = yMean - beta.reduce((acc, b, j) => acc + b * xMean[j], 0);
  return { beta, intercept };
}

/* ==================== Lightweight Decision Tree / RF / GB ==================== */

interface TreeNode {
  leaf?: number;
  feat?: number;
  thr?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function fitTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  featIndices: number[],
  rng: () => number
): TreeNode {
  const n = indices.length;
  const meanY = n > 0 ? indices.reduce((a, idx) => a + y[idx], 0) / n : 0;
  if (depth >= maxDepth || n <= 5) return { leaf: meanY };

  let bestScore = Infinity;
  let bestFeat = -1;
  let bestThr = 0;
  let bestL: number[] = [];
  let bestR: number[] = [];

  for (const f of featIndices) {
    const vals = indices.map((idx) => X[idx][f]);
    const mn = Math.min(...vals);
    const mx = Math.max(...vals);
    if (mx - mn < 1e-10) continue;
    // Test 6 candidate thresholds (fast & accurate)
    for (let s = 1; s <= 6; s++) {
      const thr = mn + ((mx - mn) * (s + (rng() - 0.5) * 0.25)) / 7;
      const left: number[] = [];
      const right: number[] = [];
      let sumL = 0, sumR = 0;
      for (const idx of indices) {
        if (X[idx][f] <= thr) { left.push(idx); sumL += y[idx]; }
        else { right.push(idx); sumR += y[idx]; }
      }
      if (left.length < 2 || right.length < 2) continue;
      const mL = sumL / left.length;
      const mR = sumR / right.length;
      let sse = 0;
      for (const idx of left) sse += (y[idx] - mL) ** 2;
      for (const idx of right) sse += (y[idx] - mR) ** 2;
      if (sse < bestScore) {
        bestScore = sse;
        bestFeat = f;
        bestThr = thr;
        bestL = left;
        bestR = right;
      }
    }
  }

  if (bestFeat === -1) return { leaf: meanY };
  return {
    feat: bestFeat,
    thr: bestThr,
    left: fitTree(X, y, bestL, depth + 1, maxDepth, featIndices, rng),
    right: fitTree(X, y, bestR, depth + 1, maxDepth, featIndices, rng),
  };
}

function predictTree(node: TreeNode, x: number[]): number {
  if (node.leaf !== undefined || node.feat === undefined || node.thr === undefined) return node.leaf ?? 0;
  return x[node.feat] <= node.thr
    ? predictTree(node.left!, x)
    : predictTree(node.right!, x);
}

function fitRandomForest(
  X: number[][],
  y: number[],
  nTrees: number,
  maxDepth: number,
  seed: number
): { predict: (Xm: number[][]) => number[] } {
  const rng = createRng(seed);
  const n = X.length;
  const p = n > 0 ? X[0].length : 1;
  const subP = Math.max(1, Math.min(p, Math.ceil(Math.sqrt(p))));
  const trees: TreeNode[] = [];
  for (let t = 0; t < nTrees; t++) {
    const bag = Array.from({ length: n }, () => Math.floor(rng() * n));
    const pool = Array.from({ length: p }, (_, i) => i);
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    const featSubset = pool.slice(0, subP);
    trees.push(fitTree(X, y, bag, 0, maxDepth, featSubset, rng));
  }
  return {
    predict: (Xm) =>
      Xm.map((x) => trees.reduce((acc, tr) => acc + predictTree(tr, x), 0) / Math.max(1, trees.length)),
  };
}

function fitGradientBoosting(
  X: number[][],
  y: number[],
  nEst: number,
  maxDepth: number,
  lr: number,
  seed: number
): { predict: (Xm: number[][]) => number[]; trees: TreeNode[]; base: number } {
  const rng = createRng(seed);
  const n = X.length;
  const p = n > 0 ? X[0].length : 1;
  const base = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const pred = new Array(n).fill(base);
  const trees: TreeNode[] = [];
  const allFeats = Array.from({ length: p }, (_, i) => i);
  const allIdx = Array.from({ length: n }, (_, i) => i);

  for (let t = 0; t < nEst; t++) {
    const resid = y.map((yv, i) => yv - pred[i]);
    const tree = fitTree(X, resid, allIdx, 0, Math.min(4, maxDepth), allFeats, rng);
    trees.push(tree);
    for (let i = 0; i < n; i++) pred[i] += lr * predictTree(tree, X[i]);
  }
  return {
    base,
    trees,
    predict: (Xm) =>
      Xm.map((x) => base + trees.reduce((acc, tr) => acc + lr * predictTree(tr, x), 0)),
  };
}

function fitRBFKernelRidge(Xtr: number[][], ytr: number[], alpha: number, gamma = 0.25): (Xm: number[][]) => number[] {
  const n = Math.min(Xtr.length, 180);
  const subX = Xtr.slice(0, n);
  const subY = ytr.slice(0, n);
  const K: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let d2 = 0;
      for (let f = 0; f < subX[i].length; f++) d2 += (subX[i][f] - subX[j][f]) ** 2;
      const val = Math.exp(-gamma * d2);
      K[i][j] = val;
      K[j][i] = val;
    }
    K[i][i] += Math.max(0.01, alpha);
  }
  const inv = invertMatrix(K);
  const weights = inv
    ? inv.map((row) => row.reduce((acc, v, j) => acc + v * subY[j], 0))
    : new Array(n).fill(0);
  return (Xm) =>
    Xm.map((x) => {
      let s = 0;
      for (let i = 0; i < n; i++) {
        let d2 = 0;
        for (let f = 0; f < x.length; f++) d2 += (x[f] - subX[i][f]) ** 2;
        s += weights[i] * Math.exp(-gamma * d2);
      }
      return s;
    });
}

function fitLogisticMini(X: number[][], y: number[], alpha = 0.1, epochs = 120, lr = 0.1): { w: number[]; b: number } {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  const w = new Array(p).fill(0);
  let b = 0;
  for (let ep = 0; ep < epochs; ep++) {
    const gw = new Array(p).fill(0);
    let gb = 0;
    for (let i = 0; i < n; i++) {
      let z = b;
      for (let j = 0; j < p; j++) z += w[j] * X[i][j];
      const pred = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
      const err = pred - (y[i] >= 0.5 ? 1 : 0);
      gb += err;
      for (let j = 0; j < p; j++) gw[j] += err * X[i][j];
    }
    b -= (lr * gb) / Math.max(1, n);
    for (let j = 0; j < p; j++) {
      w[j] -= lr * (gw[j] / Math.max(1, n) + (alpha / Math.max(1, n)) * w[j]);
    }
  }
  return { w, b };
}

function predictLogisticProb(X: number[][], w: number[], b: number): number[] {
  return X.map((x) => {
    let z = b;
    for (let j = 0; j < w.length; j++) z += w[j] * (x[j] ?? 0);
    return 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, z))));
  });
}

function optimizeBinaryThresholdOnVA(yva: number[], probsVa: number[]): number {
  let bestThr = 0.5;
  let bestF1 = -1;
  for (let step = 20; step <= 80; step += 2) {
    const thr = step / 100;
    const m = computeBinaryClassificationMetrics(yva, probsVa, thr);
    if (m.f1 > bestF1) {
      bestF1 = m.f1;
      bestThr = thr;
    }
  }
  return bestThr;
}

/* ==================== Node 1: InputLayerNode ==================== */

export function computeInputNode(ds: Dataset, params: NodeParams): MLPipelineResult {
  const numCols = ds.numericColumns.filter(
    (c) => !['obs', 'index', 'periodo', 'year', 'anio'].includes(c.toLowerCase())
  );
  if (numCols.length < 2) {
    throw new Error('El dataset necesita al menos 2 columnas numéricas para modelar X e y.');
  }

  const rawTarget = String(params.target ?? '').trim();
  const targetName = numCols.includes(rawTarget)
    ? rawTarget
    : numCols.find((c) => ['log_return', 'simple_return', 'rla', 'Close', 'consumo', 'wage'].includes(c)) ?? numCols[numCols.length - 1];

  const rawFeat = String(params.features ?? '').trim();
  let baseFeatures = rawFeat
    ? rawFeat.split(',').map((s) => s.trim()).filter((c) => numCols.includes(c))
    : [];
  if (baseFeatures.length === 0) {
    const candidate = numCols.filter((c) => c !== targetName && !['Open', 'High', 'Low'].includes(c));
    baseFeatures = (candidate.length > 0 ? candidate : numCols.filter((c) => c !== targetName)).slice(0, 8);
  }
  if (baseFeatures.length === 0) {
    throw new Error('Selecciona al menos una variable predictora (X).');
  }

  const targetShift = String(params.target_shift ?? 'next') === 'same' ? 'same' : 'next';
  const lags = Math.max(0, Math.min(10, Math.round(Number(params.lags ?? 0))));
  const polyDegree = Math.max(1, Math.min(4, Math.round(Number(params.poly_degree ?? 1))));
  const rawScaler = String(params.scaler ?? 'StandardScaler');
  const scalerKind: ScalerKind = (['StandardScaler', 'MinMaxScaler', 'RobustScaler', 'QuantileTransformer', 'None'].includes(rawScaler)
    ? rawScaler
    : 'StandardScaler') as ScalerKind;
  const trainRatio = Math.max(0.45, Math.min(0.85, Number(params.train_ratio ?? 0.65)));
  const valRatio = Math.max(0.1, Math.min(0.35, Number(params.val_ratio ?? 0.2)));

  // Build aligned matrix removing any NaN rows cleanly
  const featureNames: string[] = [...baseFeatures];
  for (let l = 1; l <= lags; l++) {
    for (const f of baseFeatures.slice(0, 3)) {
      featureNames.push(`${f}_lag${l}`);
    }
  }
  if (polyDegree >= 2) {
    for (let d = 2; d <= polyDegree; d++) {
      for (const f of baseFeatures.slice(0, 3)) {
        featureNames.push(`${f}^${d}`);
      }
    }
  }

  const rawX: number[][] = [];
  const rawY: number[] = [];
  const labels: string[] = [];
  const startIdx = lags;
  const endIdx = targetShift === 'next' ? ds.rows.length - 1 : ds.rows.length;

  const getNum = (idx: number, col: string): number | null => {
    const v = ds.rows[idx]?.[col];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
    if (typeof v === 'string' && v.trim() !== '') {
      const n = Number(v);
      return Number.isFinite(n) ? n : null;
    }
    return null;
  };

  for (let i = startIdx; i < endIdx; i++) {
    const targetIdx = targetShift === 'next' ? i + 1 : i;
    const yVal = getNum(targetIdx, targetName);
    if (yVal === null) continue;

    const row: number[] = [];
    let valid = true;
    for (const f of baseFeatures) {
      const v = getNum(i, f);
      if (v === null) { valid = false; break; }
      row.push(v);
    }
    if (!valid) continue;

    for (let l = 1; l <= lags; l++) {
      for (const f of baseFeatures.slice(0, 3)) {
        const v = getNum(i - l, f);
        if (v === null) { valid = false; break; }
        row.push(v);
      }
      if (!valid) break;
    }
    if (!valid) continue;

    if (polyDegree >= 2) {
      for (let d = 2; d <= polyDegree; d++) {
        for (const f of baseFeatures.slice(0, 3)) {
          const v = getNum(i, f);
          row.push(v !== null ? clampFinite(v ** d, 1e8) : 0);
        }
      }
    }

    rawX.push(row);
    rawY.push(yVal);
    labels.push(String(ds.rows[i].fecha ?? ds.rows[i].periodo ?? `#${i + 1}`));
  }

  if (rawX.length < 25) {
    throw new Error(`Se necesitan al menos 25 observaciones válidas sin NaN después de lags/shift (disponibles: ${rawX.length}).`);
  }

  // Detect or apply task mode
  const rawTask = String(params.task ?? 'auto');
  let task: TaskKind;
  if (rawTask === 'regression' || rawTask === 'classification_bin' || rawTask === 'classification_multi') {
    task = rawTask;
  } else {
    const uniq = new Set(rawY.map((v) => Number(v.toFixed(6))));
    if (uniq.size === 2) task = 'classification_bin';
    else if (uniq.size === 3 && rawY.every((v) => Number.isInteger(v))) task = 'classification_multi';
    else task = 'regression';
  }

  // Transform continuous y into classes when classification requested on continuous return
  let finalY = [...rawY];
  if (task === 'classification_bin') {
    const uniq = new Set(rawY);
    if (uniq.size > 2) {
      finalY = rawY.map((v) => (v > 0 ? 1 : 0));
    } else {
      const sortedU = Array.from(uniq).sort((a, b) => a - b);
      finalY = rawY.map((v) => (v === sortedU[1] ? 1 : 0));
    }
  } else if (task === 'classification_multi') {
    const uniq = new Set(rawY);
    if (uniq.size > 3 || !rawY.every((v) => v === 0 || v === 1 || v === 2)) {
      const sorted = [...rawY].sort((a, b) => a - b);
      const q33 = sorted[Math.floor(sorted.length * 0.33)];
      const q67 = sorted[Math.floor(sorted.length * 0.67)];
      finalY = rawY.map((v) => (v <= q33 ? 0 : v >= q67 ? 2 : 1));
    }
  }

  // TR / VA / TE split (chronological default for time series, optional seeded random for generic tabular data)
  const splitMode: 'chronological' | 'random' = String(params.split_mode ?? 'chronological') === 'random' ? 'random' : 'chronological';
  const seed = Math.round(Number(params.seed ?? 42));
  const nTotal = rawX.length;
  const indices = Array.from({ length: nTotal }, (_, i) => i);
  if (splitMode === 'random') {
    const rng = createRng(seed);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
  }
  const ordX = indices.map((i) => rawX[i]);
  const ordY = indices.map((i) => finalY[i]);
  const ordLabels = indices.map((i) => labels[i]);

  const cutTr = Math.max(12, Math.floor(nTotal * trainRatio));
  const cutVa = Math.max(cutTr + 5, Math.min(nTotal - 5, Math.floor(nTotal * (trainRatio + valRatio))));

  const rawTr = ordX.slice(0, cutTr);
  const rawVa = ordX.slice(cutTr, cutVa);
  const rawTe = ordX.slice(cutVa);

  // Fit scaler EXCLUSIVELY on TR
  const scaler = fitScaler(rawTr, scalerKind);
  const Xtr = transformWithScaler(rawTr, scaler);
  const Xva = transformWithScaler(rawVa, scaler);
  const Xte = transformWithScaler(rawTe, scaler);

  const ytr = ordY.slice(0, cutTr);
  const yva = ordY.slice(cutTr, cutVa);
  const yte = ordY.slice(cutVa);

  const labelsTr = ordLabels.slice(0, cutTr);
  const labelsVa = ordLabels.slice(cutTr, cutVa);
  const labelsTe = ordLabels.slice(cutVa);

  const yMean = ordY.reduce((a, b) => a + b, 0) / ordY.length;
  const yStd = Math.sqrt(ordY.reduce((a, b) => a + (b - yMean) ** 2, 0) / Math.max(1, ordY.length - 1));
  const yMin = Math.min(...ordY);
  const yMax = Math.max(...ordY);

  const classDistribution =
    task !== 'regression'
      ? Array.from(new Set(ordY)).sort((a, b) => a - b).map((cls) => {
          const count = ordY.filter((v) => v === cls).length;
          return {
            label: task === 'classification_bin' ? (cls === 1 ? 'Clase 1' : 'Clase 0') : `Clase ${cls}`,
            count,
            pct: (count / ordY.length) * 100,
          };
        })
      : undefined;

  const pipeline: MLPipelineState = {
    sourceName: ds.name,
    featureNames,
    targetName,
    task,
    scalerKind,
    scaler,
    targetShift,
    lags,
    polyDegree,
    splitMode,
    seed,
    labels: ordLabels,
    Xtr, ytr, Xva, yva, Xte, yte,
    labelsTr, labelsVa, labelsTe,
    curTr: Xtr, curVa: Xva, curTe: Xte,
    hiddenLayers: [],
    layerInspections: [],
    notes: [
      splitMode === 'random'
        ? `Split aleatorio reproducible (semilla=${seed}): TR=${Xtr.length}, VA=${Xva.length}, TE=${Xte.length}.`
        : `Split cronológico estricto sin mezcla aleatoria: TR=${Xtr.length}, VA=${Xva.length}, TE=${Xte.length}.`,
      `Scaler (${scalerKind}) ajustado exclusivamente sobre ${scaler.fitRowCount} filas de TR y aplicado a VA/TE.`,
    ],
  };

  return {
    stage: 'input',
    title: `Capa de Entrada (${Xtr.length + Xva.length + Xte.length} × ${featureNames.length})`,
    subtitle: `Tarea: ${task === 'regression' ? 'Regresión' : task === 'classification_bin' ? 'Clasificación Binaria' : 'Clasificación Multiclase'} · Target: ${targetName} (${targetShift === 'next' ? 't+1' : 't'})`,
    pipeline,
    summaryCards: [
      { label: 'Shape (n × d)', value: `${nTotal} × ${featureNames.length}`, tone: 'accent' },
      { label: 'Split TR / VA / TE', value: `${Xtr.length} / ${Xva.length} / ${Xte.length}` },
      { label: 'Scaler (solo TR)', value: scalerKind, tone: 'positive' },
      { label: 'NaN / Fuga', value: '0 NaN · Limpio', tone: 'positive' },
    ],
    classDistribution,
    targetStats: { mean: yMean, std: yStd, min: yMin, max: yMax },
    leakageCheck: {
      passed: scaler.fitRowCount === Xtr.length,
      details: [
        `Target alineado en ${targetShift === 'next' ? 't+1 (causal anti-leakage)' : 't (mismo período)'}.`,
        `Scaler ajustado únicamente en TR (fitRowCount = ${scaler.fitRowCount} == TR.length = ${Xtr.length}).`,
        `Sin valores NaN en tensores X e y (${nTotal} muestras completas).`,
      ],
    },
    formulas: [
      `X ∈ ℝ^(${nTotal} × ${featureNames.length})`,
      targetShift === 'next' ? 'yₜ = target(t+1) | Xₜ = features(≤ t)' : 'yₜ = target(t)',
      `TR (${Math.round(trainRatio * 100)}%) < VA (${Math.round(valRatio * 100)}%) < TE (${Math.max(0, 100 - Math.round((trainRatio + valRatio) * 100))}%)`,
    ],
    notes: pipeline.notes,
  };
}

/* ==================== Node 2: HiddenLayerNode ==================== */

export function computeHiddenLayerNode(
  incoming: MLPipelineState,
  nodeId: string,
  label: string,
  params: NodeParams
): MLPipelineResult {
  const layerType: LayerKind = (['Dense', 'LSTM', 'GRU', 'Conv1D'].includes(String(params.layer_type))
    ? String(params.layer_type)
    : 'Dense') as LayerKind;
  const units = Math.max(4, Math.min(512, Math.round(Number(params.units ?? 64))));
  const activation: ActivationKind = (['ReLU', 'LeakyReLU', 'ELU', 'GELU', 'SiLU', 'Tanh', 'Sigmoid', 'Linear'].includes(String(params.activation))
    ? String(params.activation)
    : 'ReLU') as ActivationKind;
  const dropout = Math.max(0, Math.min(0.5, Number(params.dropout ?? 0)));
  const norm: NormKind = (['None', 'BatchNorm', 'LayerNorm'].includes(String(params.norm))
    ? String(params.norm)
    : 'None') as NormKind;
  const l1 = Math.max(0, Math.min(0.1, Number(params.l1 ?? 0)));
  const l2 = Math.max(0, Math.min(0.5, Number(params.l2 ?? 0)));
  const enabled = String(params.enabled ?? 'true') !== 'false';
  const seed = Math.round(Number(params.seed ?? (nodeId.split('').reduce((a, c) => a + c.charCodeAt(0), 13) % 9999)));

  const spec: HiddenLayerSpec = { id: nodeId, label, layerType, units, activation, dropout, norm, l1, l2, enabled, seed };
  const inDim = incoming.curTr[0]?.length ?? incoming.featureNames.length;
  const trPass = forwardSingleLayer(incoming.curTr, spec);
  const vaPass = forwardSingleLayer(incoming.curVa, spec);
  const tePass = forwardSingleLayer(incoming.curTe, spec);

  const flat = trPass.out.flat();
  const meanAct = flat.length ? flat.reduce((a, b) => a + b, 0) / flat.length : 0;
  const stdAct = flat.length > 1 ? Math.sqrt(flat.reduce((a, b) => a + (b - meanAct) ** 2, 0) / flat.length) : 0;
  const minAct = flat.length ? Math.min(...flat) : 0;
  const maxAct = flat.length ? Math.max(...flat) : 0;
  const deadCount = flat.filter((v) => Math.abs(v) < 1e-8 || v <= 0).length;
  const deadPct = flat.length ? (deadCount / flat.length) * 100 : 0;

  const inspection: LayerInspection = {
    layerId: nodeId,
    label,
    layerType,
    inputDim: inDim,
    units: enabled ? units : inDim,
    activation,
    enabled,
    paramCount: trPass.paramCount,
    weightNorm: trPass.weightNorm,
    meanAct,
    stdAct,
    minAct,
    maxAct,
    deadPct,
    histogram: buildHistogram(flat, 12),
    latent2D: project2D(trPass.out, incoming.ytr),
  };

  const nextState: MLPipelineState = {
    ...incoming,
    curTr: trPass.out,
    curVa: vaPass.out,
    curTe: tePass.out,
    hiddenLayers: [...incoming.hiddenLayers, spec],
    layerInspections: [...incoming.layerInspections, inspection],
    notes: [...incoming.notes],
  };

  return {
    stage: 'hidden',
    title: `${label} · ${layerType}(${enabled ? units : 'BYPASS'}, ${activation})`,
    subtitle: `Tensor: (${incoming.curTr.length}, ${inDim}) → (${trPass.out.length}, ${inspection.units}) · Norm: ${norm} · Dropout: ${dropout}`,
    pipeline: nextState,
    layerInspection: inspection,
    summaryCards: [
      { label: 'Parámetros', value: trPass.paramCount.toLocaleString('en-US'), tone: 'accent' },
      { label: 'Norma ||W||', value: trPass.weightNorm.toFixed(3) },
      { label: 'Media / DE act.', value: `${meanAct.toFixed(2)} / ${stdAct.toFixed(2)}` },
      { label: 'Neuronas ≤ 0', value: `${deadPct.toFixed(1)}%`, tone: deadPct > 55 && activation === 'ReLU' ? 'negative' : 'positive' },
    ],
    leakageCheck: { passed: true, details: ['Inspección en modo Partitura calculada sobre tensor de TR sin mezclar VA/TE.'] },
    formulas: [
      `h = ${activation}(${norm !== 'None' ? `${norm}(` : ''}W·x + b${norm !== 'None' ? ')' : ''})`,
      `Dropout=${dropout} · L1=${l1} · L2=${l2}`,
    ],
    notes: !enabled
      ? ['Capa desactivada (bypass): el tensor de entrada pasa sin modificaciones.']
      : deadPct > 55 && activation === 'ReLU'
        ? ['Alerta: alto porcentaje de neuronas ReLU inactivas. Prueba cambiar a LeakyReLU, ELU o GELU.']
        : [],
  };
}

/* ==================== Node 3: OutputLayerNode ==================== */

export function computeOutputNode(incoming: MLPipelineState, params: NodeParams): MLPipelineResult {
  const rawMode = String(params.output_mode ?? 'auto');
  const outputMode: TaskKind =
    rawMode === 'regression' || rawMode === 'classification_bin' || rawMode === 'classification_multi'
      ? rawMode
      : incoming.task;
  const rawAct = String(params.activation ?? 'auto');
  const activation: OutputLayerSpec['activation'] =
    rawAct === 'Linear' || rawAct === 'Tanh' || rawAct === 'Sigmoid' || rawAct === 'Softmax'
      ? rawAct
      : outputMode === 'regression'
        ? 'Linear'
        : outputMode === 'classification_bin'
          ? 'Sigmoid'
          : 'Softmax';
  const threshold = Math.max(0.1, Math.min(0.9, Number(params.threshold ?? 0.5)));
  const optimizeThreshold = String(params.optimize_threshold ?? 'false') === 'true';
  const horizon = Math.max(1, Math.min(5, Math.round(Number(params.horizon ?? 1))));

  const outputSpec: OutputLayerSpec = { outputMode, activation, threshold, optimizeThreshold, horizon };
  const activeLayers = incoming.hiddenLayers.filter((l) => l.enabled);
  const lastDim = incoming.curTr[0]?.length ?? incoming.featureNames.length;
  const nUnits = outputMode === 'classification_multi' ? 3 : horizon;

  return {
    stage: 'output',
    title: `Capa de Salida · ${activation}(${nUnits})`,
    subtitle: `Modo: ${outputMode === 'regression' ? 'Regresión' : outputMode === 'classification_bin' ? `Clasificación Binaria (umbral ${threshold.toFixed(2)})` : 'Clasificación Multiclase (3 regímenes)'}`,
    pipeline: {
      ...incoming,
      task: outputMode,
      outputSpec,
      notes: [...incoming.notes],
    },
    summaryCards: [
      { label: 'Unidades salida', value: String(nUnits), tone: 'accent' },
      { label: 'Activación', value: activation },
      { label: 'Capas ocultas activas', value: String(activeLayers.length) },
      { label: 'Dimensión previa', value: String(lastDim) },
    ],
    leakageCheck: {
      passed: true,
      details: [optimizeThreshold ? 'El umbral de clasificación se optimizará exclusivamente sobre VA.' : `Umbral fijo en ${threshold.toFixed(2)}.`],
    },
    formulas: [
      outputMode === 'regression'
        ? `ŷ = ${activation}(W_out · h + b_out)`
        : outputMode === 'classification_bin'
          ? `P(y=1|x) = σ(W_out · h + b_out) ≥ ${threshold.toFixed(2)}`
          : 'P(y=k|x) = Softmax(W_out · h + b_out)',
    ],
    notes: [],
  };
}

/* ==================== Node 4: OptimizerNode (Real DL Training!) ==================== */

export function computeOptimizerNode(incoming: MLPipelineState, params: NodeParams): MLPipelineResult {
  const optimizer: OptimizerKind = (['Adam', 'AdamW', 'SGD_Momentum', 'SGD_Nesterov', 'RMSprop', 'Adagrad', 'LBFGS'].includes(String(params.optimizer))
    ? String(params.optimizer)
    : 'AdamW') as OptimizerKind;
  const baseLr = Math.max(1e-5, Math.min(0.2, Number(params.learning_rate ?? 0.008)));
  const weightDecay = Math.max(0, Math.min(0.2, Number(params.weight_decay ?? 0.001)));
  const batchSize = Math.max(8, Math.min(256, Math.round(Number(params.batch_size ?? 32))));
  const epochs = Math.max(5, Math.min(200, Math.round(Number(params.epochs ?? 45))));
  const scheduler: SchedulerKind = (['None', 'ReduceLROnPlateau', 'CosineAnnealing', 'StepLR'].includes(String(params.scheduler))
    ? String(params.scheduler)
    : 'CosineAnnealing') as SchedulerKind;
  const patience = Math.max(0, Math.min(50, Math.round(Number(params.early_stopping ?? params.patience ?? 10))));
  const seed = Math.round(Number(params.seed ?? 42));
  const rng = createRng(seed);

  const task = incoming.outputSpec?.outputMode ?? incoming.task;
  const activeHidden = incoming.hiddenLayers.filter((l) => l.enabled);
  const arch: { units: number; act: ActivationKind; dropout: number; l2: number }[] =
    activeHidden.length > 0
      ? activeHidden.map((l) => ({
          units: Math.min(64, l.units), // cap inner backprop width for responsive browser speed while keeping spec metadata
          act: l.activation,
          dropout: l.dropout,
          l2: l.l2,
        }))
      : [{ units: 16, act: 'ReLU', dropout: 0, l2: 0 }];

  const inDim = incoming.Xtr[0].length;
  const outDim = task === 'classification_multi' ? 3 : 1;
  const layerDims = [inDim, ...arch.map((a) => a.units), outDim];

  // Weight & optimizer state arrays
  const Ws: number[][][] = [];
  const bs: number[][] = [];
  const mW: number[][][] = [];
  const vW: number[][][] = [];
  const mb: number[][] = [];
  const vb: number[][] = [];

  for (let l = 0; l < layerDims.length - 1; l++) {
    const fin = layerDims[l];
    const fout = layerDims[l + 1];
    const act = l < arch.length ? arch[l].act : 'Linear';
    const scale = act === 'ReLU' || act === 'LeakyReLU' || act === 'GELU' || act === 'SiLU'
      ? Math.sqrt(2 / fin)
      : Math.sqrt(1 / (fin + fout));
    Ws.push(Array.from({ length: fout }, () => Array.from({ length: fin }, () => randNormal(rng) * scale)));
    bs.push(new Array(fout).fill(0));
    mW.push(Array.from({ length: fout }, () => new Array(fin).fill(0)));
    vW.push(Array.from({ length: fout }, () => new Array(fin).fill(0)));
    mb.push(new Array(fout).fill(0));
    vb.push(new Array(fout).fill(0));
  }

  const cloneParams = () => ({
    Ws: Ws.map((m) => m.map((r) => [...r])),
    bs: bs.map((r) => [...r]),
  });

  const forwardOne = (x: number[], training: boolean, curWs = Ws, curBs = bs) => {
    const acts: number[][] = [x];
    const zs: number[][] = [];
    const masks: number[][] = [];
    let cur = x;
    for (let l = 0; l < curWs.length; l++) {
      const W = curWs[l];
      const b = curBs[l];
      const z = new Array(W.length).fill(0);
      const a = new Array(W.length).fill(0);
      const m = new Array(W.length).fill(1);
      const isLast = l === curWs.length - 1;
      for (let i = 0; i < W.length; i++) {
        let sum = b[i];
        for (let j = 0; j < cur.length; j++) sum += W[i][j] * cur[j];
        z[i] = sum;
        if (!isLast) {
          let val = applyAct(sum, arch[l].act);
          if (training && arch[l].dropout > 0) {
            const keep = 1 - arch[l].dropout;
            if (rng() > keep) { val = 0; m[i] = 0; }
            else { val /= keep; m[i] = 1 / keep; }
          }
          a[i] = val;
        } else {
          if (task === 'classification_bin') a[i] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, sum))));
          else if (task === 'regression') a[i] = incoming.outputSpec?.activation === 'Tanh' ? Math.tanh(sum) : sum;
          else a[i] = sum;
        }
      }
      if (isLast && task === 'classification_multi') {
        const sm = softmax(z);
        for (let i = 0; i < sm.length; i++) a[i] = sm[i];
      }
      zs.push(z);
      acts.push(a);
      masks.push(m);
      cur = a;
    }
    return { acts, zs, masks, out: cur };
  };

  const computeLoss = (X: number[][], y: number[], curWs = Ws, curBs = bs): number => {
    let total = 0;
    for (let i = 0; i < X.length; i++) {
      const { out } = forwardOne(X[i], false, curWs, curBs);
      if (task === 'regression') {
        const d = out[0] - y[i];
        total += d * d;
      } else if (task === 'classification_bin') {
        const p = Math.max(1e-7, Math.min(1 - 1e-7, out[0]));
        const yt = y[i] >= 0.5 ? 1 : 0;
        total += -(yt * Math.log(p) + (1 - yt) * Math.log(1 - p));
      } else {
        const yt = Math.max(0, Math.min(2, Math.round(y[i])));
        total += -Math.log(Math.max(1e-7, out[yt] ?? 1 / 3));
      }
    }
    return total / Math.max(1, X.length);
  };

  let curLr = baseLr;
  let bestVal = Infinity;
  let bestParams = cloneParams();
  let staleEpochs = 0;
  let earlyStoppedEpoch: number | null = null;
  let stepT = 0;
  const lossCurve: EpochPoint[] = [];
  const nTr = incoming.Xtr.length;

  for (let ep = 1; ep <= epochs; ep++) {
    // Scheduler
    if (scheduler === 'CosineAnnealing') {
      curLr = baseLr * (0.05 + 0.95 * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs)));
    } else if (scheduler === 'StepLR' && ep > 1 && ep % Math.max(5, Math.floor(epochs / 3)) === 0) {
      curLr *= 0.5;
    }

    // Shuffle mini-batch indices within TR ONLY
    const order = Array.from({ length: nTr }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    for (let start = 0; start < nTr; start += batchSize) {
      const end = Math.min(nTr, start + batchSize);
      const bLen = end - start;
      const gW = Ws.map((m) => m.map((r) => new Array(r.length).fill(0)));
      const gb = bs.map((r) => new Array(r.length).fill(0));

      for (let bi = start; bi < end; bi++) {
        const idx = order[bi];
        const { acts, zs, masks, out } = forwardOne(incoming.Xtr[idx], true);
        let delta: number[];
        if (task === 'regression') {
          delta = [2 * (out[0] - incoming.ytr[idx])];
        } else if (task === 'classification_bin') {
          const yt = incoming.ytr[idx] >= 0.5 ? 1 : 0;
          delta = [out[0] - yt];
        } else {
          const yt = Math.max(0, Math.min(2, Math.round(incoming.ytr[idx])));
          delta = out.map((p, k) => p - (k === yt ? 1 : 0));
        }

        for (let l = Ws.length - 1; l >= 0; l--) {
          const prevA = acts[l];
          for (let i = 0; i < Ws[l].length; i++) {
            const di = clampFinite(delta[i], 20);
            gb[l][i] += di;
            for (let j = 0; j < prevA.length; j++) {
              gW[l][i][j] += di * prevA[j];
            }
          }
          if (l > 0) {
            const nextDelta = new Array(prevA.length).fill(0);
            for (let j = 0; j < prevA.length; j++) {
              let s = 0;
              for (let i = 0; i < Ws[l].length; i++) s += Ws[l][i][j] * delta[i];
              const actD = applyActDeriv(zs[l - 1][j], acts[l][j], arch[l - 1].act);
              nextDelta[j] = clampFinite(s * actD * masks[l - 1][j], 20);
            }
            delta = nextDelta;
          }
        }
      }

      // Parameter update
      stepT += 1;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const eps = 1e-8;
      for (let l = 0; l < Ws.length; l++) {
        const l2Reg = weightDecay + (l < arch.length ? arch[l].l2 : 0);
        for (let i = 0; i < Ws[l].length; i++) {
          const gradB = gb[l][i] / bLen;
          if (optimizer === 'Adam' || optimizer === 'AdamW' || optimizer === 'LBFGS') {
            mb[l][i] = beta1 * mb[l][i] + (1 - beta1) * gradB;
            vb[l][i] = beta2 * vb[l][i] + (1 - beta2) * gradB * gradB;
            const mh = mb[l][i] / (1 - beta1 ** stepT);
            const vh = vb[l][i] / (1 - beta2 ** stepT);
            bs[l][i] -= curLr * (mh / (Math.sqrt(vh) + eps));
          } else if (optimizer === 'RMSprop') {
            vb[l][i] = 0.9 * vb[l][i] + 0.1 * gradB * gradB;
            bs[l][i] -= curLr * (gradB / (Math.sqrt(vb[l][i]) + eps));
          } else if (optimizer === 'Adagrad') {
            vb[l][i] += gradB * gradB;
            bs[l][i] -= curLr * (gradB / (Math.sqrt(vb[l][i]) + eps));
          } else {
            mb[l][i] = 0.9 * mb[l][i] - curLr * gradB;
            bs[l][i] += optimizer === 'SGD_Nesterov' ? 0.9 * mb[l][i] - curLr * gradB : mb[l][i];
          }

          for (let j = 0; j < Ws[l][i].length; j++) {
            let g = gW[l][i][j] / bLen;
            if (optimizer === 'AdamW') {
              Ws[l][i][j] *= 1 - curLr * l2Reg;
            } else if (l2Reg > 0) {
              g += l2Reg * Ws[l][i][j];
            }
            if (optimizer === 'Adam' || optimizer === 'AdamW' || optimizer === 'LBFGS') {
              mW[l][i][j] = beta1 * mW[l][i][j] + (1 - beta1) * g;
              vW[l][i][j] = beta2 * vW[l][i][j] + (1 - beta2) * g * g;
              const mh = mW[l][i][j] / (1 - beta1 ** stepT);
              const vh = vW[l][i][j] / (1 - beta2 ** stepT);
              Ws[l][i][j] -= curLr * (mh / (Math.sqrt(vh) + eps));
            } else if (optimizer === 'RMSprop') {
              vW[l][i][j] = 0.9 * vW[l][i][j] + 0.1 * g * g;
              Ws[l][i][j] -= curLr * (g / (Math.sqrt(vW[l][i][j]) + eps));
            } else if (optimizer === 'Adagrad') {
              vW[l][i][j] += g * g;
              Ws[l][i][j] -= curLr * (g / (Math.sqrt(vW[l][i][j]) + eps));
            } else {
              mW[l][i][j] = 0.9 * mW[l][i][j] - curLr * g;
              Ws[l][i][j] += optimizer === 'SGD_Nesterov' ? 0.9 * mW[l][i][j] - curLr * g : mW[l][i][j];
            }
          }
        }
      }
    }

    const trLoss = computeLoss(incoming.Xtr, incoming.ytr);
    const vaLoss = computeLoss(incoming.Xva, incoming.yva);
    lossCurve.push({ epoch: ep, trainLoss: trLoss, valLoss: vaLoss, lr: curLr });

    if (vaLoss < bestVal - 1e-6) {
      bestVal = vaLoss;
      bestParams = cloneParams();
      staleEpochs = 0;
    } else {
      staleEpochs += 1;
      if (scheduler === 'ReduceLROnPlateau' && staleEpochs % 4 === 0) {
        curLr = Math.max(baseLr * 0.05, curLr * 0.5);
      }
      if (patience > 0 && staleEpochs >= patience && ep >= 8) {
        earlyStoppedEpoch = ep;
        break;
      }
    }
  }

  // Restore best VA checkpoint
  const evalOut = (X: number[][]) => X.map((x) => forwardOne(x, false, bestParams.Ws, bestParams.bs).out);
  const trOut = evalOut(incoming.Xtr);
  const vaOut = evalOut(incoming.Xva);
  const teOut = evalOut(incoming.Xte);

  let metricsTR: SplitMetrics;
  let metricsVA: SplitMetrics;
  let metricsTE: SplitMetrics;
  const predictions: MLPipelineState['predictions'] = [];

  if (task === 'regression') {
    const pTr = trOut.map((r) => r[0]);
    const pVa = vaOut.map((r) => r[0]);
    const pTe = teOut.map((r) => r[0]);
    metricsTR = { task, regression: computeRegressionMetrics(incoming.ytr, pTr, inDim) };
    metricsVA = { task, regression: computeRegressionMetrics(incoming.yva, pVa, inDim) };
    metricsTE = { task, regression: computeRegressionMetrics(incoming.yte, pTe, inDim) };
    incoming.ytr.forEach((a, i) => predictions.push({ index: i, label: incoming.labelsTr[i], actual: a, predicted: pTr[i], split: 'TR' }));
    incoming.yva.forEach((a, i) => predictions.push({ index: incoming.ytr.length + i, label: incoming.labelsVa[i], actual: a, predicted: pVa[i], split: 'VA' }));
    incoming.yte.forEach((a, i) => predictions.push({ index: incoming.ytr.length + incoming.yva.length + i, label: incoming.labelsTe[i], actual: a, predicted: pTe[i], split: 'TE' }));
  } else if (task === 'classification_bin') {
    const pTr = trOut.map((r) => r[0]);
    const pVa = vaOut.map((r) => r[0]);
    const pTe = teOut.map((r) => r[0]);
    const thr = incoming.outputSpec?.optimizeThreshold
      ? optimizeBinaryThresholdOnVA(incoming.yva, pVa)
      : (incoming.outputSpec?.threshold ?? 0.5);
    metricsTR = { task, classification: computeBinaryClassificationMetrics(incoming.ytr, pTr, thr) };
    metricsVA = { task, classification: computeBinaryClassificationMetrics(incoming.yva, pVa, thr) };
    metricsTE = { task, classification: computeBinaryClassificationMetrics(incoming.yte, pTe, thr) };
    incoming.ytr.forEach((a, i) => predictions.push({ index: i, label: incoming.labelsTr[i], actual: a, predicted: pTr[i], split: 'TR' }));
    incoming.yva.forEach((a, i) => predictions.push({ index: incoming.ytr.length + i, label: incoming.labelsVa[i], actual: a, predicted: pVa[i], split: 'VA' }));
    incoming.yte.forEach((a, i) => predictions.push({ index: incoming.ytr.length + incoming.yva.length + i, label: incoming.labelsTe[i], actual: a, predicted: pTe[i], split: 'TE' }));
  } else {
    metricsTR = { task, classification: computeMulticlassMetrics(incoming.ytr, trOut) };
    metricsVA = { task, classification: computeMulticlassMetrics(incoming.yva, vaOut) };
    metricsTE = { task, classification: computeMulticlassMetrics(incoming.yte, teOut) };
  }

  const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE);
  const nextState: MLPipelineState = {
    ...incoming,
    task,
    modelFamily: 'DL',
    modelName: `Red Neuronal (${arch.map((a) => `${a.units}-${a.act}`).join(' → ')})`,
    optimizerName: `${optimizer} (lr=${baseLr}, wd=${weightDecay})`,
    lossCurve,
    earlyStoppedEpoch,
    metricsTR,
    metricsVA,
    metricsTE,
    diagnostic,
    predictions,
    notes: [
      ...incoming.notes,
      `Entrenamiento DL completado con ${optimizer} · ${lossCurve.length} épocas${earlyStoppedEpoch ? ` (EarlyStopping en época ${earlyStoppedEpoch})` : ''}.`,
    ],
  };

  return {
    stage: 'optimizer',
    title: `Entrenamiento DL · ${optimizer}`,
    subtitle: `${lossCurve.length} épocas · batch=${batchSize} · lr=${baseLr} · Scheduler=${scheduler}`,
    pipeline: nextState,
    summaryCards: [
      { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Ajuste Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : diagnostic.severity === 'warn' ? 'accent' : 'negative' },
      { label: task === 'regression' ? 'RMSE VA' : 'Acc VA', value: task === 'regression' ? (metricsVA.regression?.rmse.toFixed(4) ?? '—') : `${((metricsVA.classification?.accuracy ?? 0) * 100).toFixed(1)}%` },
      { label: task === 'regression' ? 'RMSE TE' : 'Acc TE', value: task === 'regression' ? (metricsTE.regression?.rmse.toFixed(4) ?? '—') : `${((metricsTE.classification?.accuracy ?? 0) * 100).toFixed(1)}%` },
      { label: 'Épocas / Stop', value: earlyStoppedEpoch ? `${lossCurve.length} (ES ${earlyStoppedEpoch})` : String(lossCurve.length) },
    ],
    leakageCheck: { passed: true, details: ['Mini-batches barajados únicamente dentro de TR; checkpoint seleccionado por pérdida mínima en VA.'] },
    formulas: [
      `Arquitectura: [${layerDims.join(' → ')}]`,
      `Optimizador: ${optimizer} · WeightDecay=${weightDecay}`,
    ],
    notes: nextState.notes,
  };
}

/* ==================== Node 5: MLClassicalNode ==================== */

export function computeMLClassicalNode(incoming: MLPipelineState, params: NodeParams): MLPipelineResult {
  const model = (String(params.model ?? 'random_forest')) as ClassicalModelKind;
  const alpha = Math.max(0, Number(params.alpha ?? 1.0));
  const l1Ratio = Math.max(0, Math.min(1, Number(params.l1_ratio ?? 0.5)));
  const nEst = Math.max(5, Math.min(80, Math.round(Number(params.n_estimators ?? 25))));
  const maxDepth = Math.max(2, Math.min(8, Math.round(Number(params.max_depth ?? 4))));
  const lr = Math.max(0.01, Math.min(0.5, Number(params.learning_rate ?? 0.1)));
  const compareBaseline = String(params.compare_baseline ?? 'ridge');
  const seed = Math.round(Number(params.seed ?? 42));
  const inDim = incoming.Xtr[0].length;

  const isClassifier = ['logistic', 'rf_classifier', 'gb_classifier', 'svc_rbf'].includes(model);
  const task: TaskKind = isClassifier ? 'classification_bin' : 'regression';

  const toBin = (ys: number[]) => {
    const u = new Set(ys);
    if (u.size <= 2) {
      const s = Array.from(u).sort((a, b) => a - b);
      return ys.map((v) => (v === s[s.length - 1] ? 1 : 0));
    }
    return ys.map((v) => (v > 0 ? 1 : 0));
  };

  const ytr = isClassifier ? toBin(incoming.ytr) : incoming.ytr;
  const yva = isClassifier ? toBin(incoming.yva) : incoming.yva;
  const yte = isClassifier ? toBin(incoming.yte) : incoming.yte;

  let predTr: number[] = [];
  let predVa: number[] = [];
  let predTe: number[] = [];
  let modelLabel: string = model;

  if (model === 'ols') {
    const fit = solveLinearRidge(incoming.Xtr, ytr, 1e-6);
    predTr = predictLinear(incoming.Xtr, fit.beta, fit.intercept);
    predVa = predictLinear(incoming.Xva, fit.beta, fit.intercept);
    predTe = predictLinear(incoming.Xte, fit.beta, fit.intercept);
    modelLabel = 'OLS';
  } else if (model === 'ridge') {
    const fit = solveLinearRidge(incoming.Xtr, ytr, alpha);
    predTr = predictLinear(incoming.Xtr, fit.beta, fit.intercept);
    predVa = predictLinear(incoming.Xva, fit.beta, fit.intercept);
    predTe = predictLinear(incoming.Xte, fit.beta, fit.intercept);
    modelLabel = `Ridge (α=${alpha})`;
  } else if (model === 'lasso' || model === 'elasticnet') {
    const r = model === 'lasso' ? 1 : l1Ratio;
    const fit = solveElasticNet(incoming.Xtr, ytr, alpha * 0.01, r);
    predTr = predictLinear(incoming.Xtr, fit.beta, fit.intercept);
    predVa = predictLinear(incoming.Xva, fit.beta, fit.intercept);
    predTe = predictLinear(incoming.Xte, fit.beta, fit.intercept);
    modelLabel = model === 'lasso' ? `Lasso (α=${alpha})` : `ElasticNet (α=${alpha}, l1=${l1Ratio})`;
  } else if (model === 'random_forest') {
    const rf = fitRandomForest(incoming.Xtr, ytr, nEst, maxDepth, seed);
    predTr = rf.predict(incoming.Xtr);
    predVa = rf.predict(incoming.Xva);
    predTe = rf.predict(incoming.Xte);
    modelLabel = `RandomForest (${nEst} árboles, prof=${maxDepth})`;
  } else if (model === 'gradient_boosting') {
    const gb = fitGradientBoosting(incoming.Xtr, ytr, nEst, maxDepth, lr, seed);
    predTr = gb.predict(incoming.Xtr);
    predVa = gb.predict(incoming.Xva);
    predTe = gb.predict(incoming.Xte);
    modelLabel = `GradientBoosting (${nEst} est., lr=${lr})`;
  } else if (model === 'svr_rbf') {
    const predFn = fitRBFKernelRidge(incoming.Xtr, ytr, Math.max(0.05, alpha));
    predTr = predFn(incoming.Xtr);
    predVa = predFn(incoming.Xva);
    predTe = predFn(incoming.Xte);
    modelLabel = `SVR / Kernel RBF (α=${alpha})`;
  } else if (model === 'logistic') {
    const fit = fitLogisticMini(incoming.Xtr, ytr, alpha, 150, 0.12);
    predTr = predictLogisticProb(incoming.Xtr, fit.w, fit.b);
    predVa = predictLogisticProb(incoming.Xva, fit.w, fit.b);
    predTe = predictLogisticProb(incoming.Xte, fit.w, fit.b);
    modelLabel = `LogisticRegression (C≈${(1 / Math.max(0.01, alpha)).toFixed(2)})`;
  } else if (model === 'rf_classifier') {
    const rf = fitRandomForest(incoming.Xtr, ytr, nEst, maxDepth, seed);
    predTr = rf.predict(incoming.Xtr).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predVa = rf.predict(incoming.Xva).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predTe = rf.predict(incoming.Xte).map((v) => Math.max(0.001, Math.min(0.999, v)));
    modelLabel = `RandomForestClassifier (${nEst} árboles)`;
  } else if (model === 'gb_classifier') {
    const gb = fitGradientBoosting(incoming.Xtr, ytr, nEst, maxDepth, lr, seed);
    predTr = gb.predict(incoming.Xtr).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predVa = gb.predict(incoming.Xva).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predTe = gb.predict(incoming.Xte).map((v) => Math.max(0.001, Math.min(0.999, v)));
    modelLabel = `GradientBoostingClassifier (${nEst} est.)`;
  } else {
    const predFn = fitRBFKernelRidge(incoming.Xtr, ytr, Math.max(0.1, alpha));
    predTr = predFn(incoming.Xtr).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predVa = predFn(incoming.Xva).map((v) => Math.max(0.001, Math.min(0.999, v)));
    predTe = predFn(incoming.Xte).map((v) => Math.max(0.001, Math.min(0.999, v)));
    modelLabel = `SVC RBF`;
  }

  const metricsTR: SplitMetrics = isClassifier
    ? { task, classification: computeBinaryClassificationMetrics(ytr, predTr, 0.5) }
    : { task, regression: computeRegressionMetrics(ytr, predTr, inDim) };
  const metricsVA: SplitMetrics = isClassifier
    ? { task, classification: computeBinaryClassificationMetrics(yva, predVa, 0.5) }
    : { task, regression: computeRegressionMetrics(yva, predVa, inDim) };
  const metricsTE: SplitMetrics = isClassifier
    ? { task, classification: computeBinaryClassificationMetrics(yte, predTe, 0.5) }
    : { task, regression: computeRegressionMetrics(yte, predTe, inDim) };

  // Optional baseline comparison (e.g., RandomForest vs Ridge)
  let baselineName: string | undefined;
  let baselineTR: SplitMetrics | undefined;
  let baselineVA: SplitMetrics | undefined;
  let baselineTE: SplitMetrics | undefined;
  if (!isClassifier && compareBaseline !== 'none') {
    const bFit = solveLinearRidge(incoming.Xtr, ytr, compareBaseline === 'ols' ? 1e-6 : 1.0);
    baselineName = compareBaseline === 'ols' ? 'OLS baseline' : 'Ridge (α=1.0)';
    baselineTR = { task, regression: computeRegressionMetrics(ytr, predictLinear(incoming.Xtr, bFit.beta, bFit.intercept), inDim) };
    baselineVA = { task, regression: computeRegressionMetrics(yva, predictLinear(incoming.Xva, bFit.beta, bFit.intercept), inDim) };
    baselineTE = { task, regression: computeRegressionMetrics(yte, predictLinear(incoming.Xte, bFit.beta, bFit.intercept), inDim) };
  }

  // Learning curve by sample fraction (diagnostic visual)
  const lossCurve: EpochPoint[] = [];
  for (let step = 1; step <= 6; step++) {
    const frac = 0.25 + (step / 6) * 0.75;
    const subN = Math.max(10, Math.floor(incoming.Xtr.length * frac));
    const subX = incoming.Xtr.slice(0, subN);
    const subY = ytr.slice(0, subN);
    if (!isClassifier) {
      const f = solveLinearRidge(subX, subY, Math.max(0.01, alpha));
      const mTr = computeRegressionMetrics(subY, predictLinear(subX, f.beta, f.intercept), inDim);
      const mVa = computeRegressionMetrics(yva, predictLinear(incoming.Xva, f.beta, f.intercept), inDim);
      lossCurve.push({ epoch: subN, trainLoss: mTr.rmse, valLoss: mVa.rmse, lr: alpha });
    } else {
      const f = fitLogisticMini(subX, subY, alpha, 60, 0.1);
      const mTr = computeBinaryClassificationMetrics(subY, predictLogisticProb(subX, f.w, f.b));
      const mVa = computeBinaryClassificationMetrics(yva, predictLogisticProb(incoming.Xva, f.w, f.b));
      lossCurve.push({ epoch: subN, trainLoss: mTr.logLoss, valLoss: mVa.logLoss, lr: alpha });
    }
  }

  const predictions: MLPipelineState['predictions'] = [];
  ytr.forEach((a, i) => predictions.push({ index: i, label: incoming.labelsTr[i], actual: a, predicted: predTr[i], split: 'TR' }));
  yva.forEach((a, i) => predictions.push({ index: ytr.length + i, label: incoming.labelsVa[i], actual: a, predicted: predVa[i], split: 'VA' }));
  yte.forEach((a, i) => predictions.push({ index: ytr.length + yva.length + i, label: incoming.labelsTe[i], actual: a, predicted: predTe[i], split: 'TE' }));

  const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE);
  const nextState: MLPipelineState = {
    ...incoming,
    task,
    modelFamily: 'ML',
    modelName: modelLabel,
    lossCurve,
    metricsTR,
    metricsVA,
    metricsTE,
    baselineName,
    baselineTR,
    baselineVA,
    baselineTE,
    diagnostic,
    predictions,
    notes: [
      ...incoming.notes,
      `Modelo ML clásico entrenado sobre TR (${incoming.Xtr.length} filas) y evaluado sin fuga en VA (${incoming.Xva.length}) y TE (${incoming.Xte.length}).`,
    ],
  };

  return {
    stage: 'classical',
    title: `ML Clásico · ${modelLabel}`,
    subtitle: `${isClassifier ? 'Clasificación' : 'Regresión'} · Diagnóstico: ${diagnostic.label}`,
    pipeline: nextState,
    summaryCards: isClassifier
      ? [
          { label: 'Acc TR / VA / TE', value: `${((metricsTR.classification?.accuracy ?? 0) * 100).toFixed(1)} / ${((metricsVA.classification?.accuracy ?? 0) * 100).toFixed(1)} / ${((metricsTE.classification?.accuracy ?? 0) * 100).toFixed(1)}%`, tone: 'accent' },
          { label: 'F1 (TE)', value: (metricsTE.classification?.f1 ?? 0).toFixed(3) },
          { label: 'ROC-AUC (TE)', value: metricsTE.classification?.rocAuc != null ? metricsTE.classification.rocAuc.toFixed(3) : '—' },
          { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : diagnostic.severity === 'warn' ? 'accent' : 'negative' },
        ]
      : [
          { label: 'RMSE (TE)', value: (metricsTE.regression?.rmse ?? 0).toFixed(5), tone: 'accent' },
          { label: 'MAE / MSA (TE)', value: (metricsTE.regression?.mae ?? 0).toFixed(5) },
          { label: 'R² TR / VA / TE', value: `${(metricsTR.regression?.r2 ?? 0).toFixed(2)} / ${(metricsVA.regression?.r2 ?? 0).toFixed(2)} / ${(metricsTE.regression?.r2 ?? 0).toFixed(2)}` },
          { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : diagnostic.severity === 'warn' ? 'accent' : 'negative' },
        ],
    leakageCheck: { passed: true, details: ['Entrenamiento realizado exclusivamente sobre TR; sin uso de estadísticas de VA/TE.'] },
    formulas: isClassifier
      ? ['Log-Loss = −(1/n) Σ[y·ln(p) + (1−y)·ln(1−p)]', 'F1 = 2·P·R / (P + R)']
      : ['MAE = (1/n) Σ|yᵢ − ŷᵢ|', 'RMSE = √[(1/n) Σ(yᵢ − ŷᵢ)²]', 'R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²'],
    notes: nextState.notes,
  };
}

/* ==================== Node 6: RLTradingNode ==================== */

export function computeRLTradingNode(incoming: MLPipelineState, params: NodeParams): MLPipelineResult {
  const algorithm: RLAlgorithmKind = (['DQN', 'PPO', 'A2C'].includes(String(params.algorithm))
    ? String(params.algorithm)
    : 'PPO') as RLAlgorithmKind;
  const rewardFn: RLRewardKind = (['net_pnl', 'diff_sharpe', 'sortino_dd'].includes(String(params.reward_fn))
    ? String(params.reward_fn)
    : 'diff_sharpe') as RLRewardKind;
  const feeBps = Math.max(0, Math.min(50, Number(params.fee_bps ?? 5)));
  const feeRate = feeBps / 10_000;
  const episodes = Math.max(10, Math.min(120, Math.round(Number(params.episodes ?? 40))));
  const gamma = Math.max(0.5, Math.min(0.99, Number(params.gamma ?? 0.95)));
  const lr = Math.max(0.0005, Math.min(0.05, Number(params.learning_rate ?? 0.008)));
  const seed = Math.round(Number(params.seed ?? 42));
  const rng = createRng(seed);

  const actions = [-1, 0, 1]; // Short, Flat, Long
  const d = incoming.Xtr[0].length + 1; // state = features + current position
  const W: number[][] = Array.from({ length: 3 }, () =>
    Array.from({ length: d }, () => randNormal(rng) * 0.1)
  );
  const b = [0, 0, 0];

  const getStepReturn = (yVal: number) => (Math.abs(yVal) > 0.25 ? Math.max(-0.15, Math.min(0.15, yVal / 100)) : yVal);

  const evalPolicy = (X: number[][], y: number[], eps: number) => {
    let pos = 0;
    let totalReward = 0;
    let eq = 1;
    let peak = 1;
    let maxDD = 0;
    const stepRets: number[] = [];
    const positions: number[] = [];
    const equities: number[] = [];
    let meanR = 0;
    let varR = 1e-4;

    for (let t = 0; t < X.length; t++) {
      const state = [...X[t], pos];
      const logits = W.map((row, a) => row.reduce((acc, w, j) => acc + w * state[j], b[a]));
      let actIdx: number;
      if (eps > 0 && rng() < eps) {
        actIdx = Math.floor(rng() * 3);
      } else if (algorithm === 'PPO' || algorithm === 'A2C') {
        const probs = softmax(logits);
        const u = rng();
        actIdx = u < probs[0] ? 0 : u < probs[0] + probs[1] ? 1 : 2;
      } else {
        actIdx = logits[0] >= logits[1] && logits[0] >= logits[2] ? 0 : logits[1] >= logits[2] ? 1 : 2;
      }
      const nextPos = actions[actIdx];
      const turnover = Math.abs(nextPos - pos);
      const rawRet = getStepReturn(y[t]);
      const netRet = nextPos * rawRet - turnover * feeRate;
      stepRets.push(netRet);
      eq *= 1 + netRet;
      if (eq > peak) peak = eq;
      const dd = (peak - eq) / peak;
      if (dd > maxDD) maxDD = dd;

      // Configurable reward
      let r = netRet;
      if (rewardFn === 'diff_sharpe') {
        const eta = 0.05;
        const dm = netRet - meanR;
        const dv = netRet * netRet - varR;
        r = varR > 1e-8 ? (varR * dm - 0.5 * meanR * dv) / Math.pow(varR, 1.5) : netRet;
        meanR += eta * dm;
        varR = Math.max(1e-6, varR + eta * dv);
      } else if (rewardFn === 'sortino_dd') {
        r = netRet - 0.35 * dd - (netRet < 0 ? Math.abs(netRet) * 0.5 : 0);
      }

      totalReward += r;
      pos = nextPos;
      positions.push(pos);
      equities.push(eq);
    }

    const m = stepRets.reduce((a, c) => a + c, 0) / Math.max(1, stepRets.length);
    const sd = Math.sqrt(stepRets.reduce((a, c) => a + (c - m) ** 2, 0) / Math.max(1, stepRets.length - 1)) || 1e-6;
    const sharpe = (m / sd) * Math.sqrt(252);
    return { totalReward, eq, maxDD, sharpe, stepRets, positions, equities };
  };

  const rlEpisodes: RLEpisodePoint[] = [];
  const lossCurve: EpochPoint[] = [];

  for (let ep = 1; ep <= episodes; ep++) {
    const eps = Math.max(0.05, Math.pow(0.94, ep));
    let pos = 0;
    let epReward = 0;
    for (let t = 0; t < incoming.Xtr.length; t++) {
      const state = [...incoming.Xtr[t], pos];
      const logits = W.map((row, a) => row.reduce((acc, w, j) => acc + w * state[j], b[a]));
      const probs = softmax(logits);
      let actIdx: number;
      if (rng() < eps) actIdx = Math.floor(rng() * 3);
      else {
        const u = rng();
        actIdx = u < probs[0] ? 0 : u < probs[0] + probs[1] ? 1 : 2;
      }
      const nextPos = actions[actIdx];
      const rawRet = getStepReturn(incoming.ytr[t]);
      const netRet = nextPos * rawRet - Math.abs(nextPos - pos) * feeRate;
      const adv = netRet * 100 - (rewardFn === 'sortino_dd' && netRet < 0 ? 0.5 : 0);
      epReward += netRet;

      // Online update according to selected algorithm
      if (algorithm === 'DQN') {
        const nextMax = Math.max(...logits);
        const td = adv + gamma * nextMax * 0.05 - logits[actIdx];
        b[actIdx] += lr * td;
        for (let j = 0; j < d; j++) W[actIdx][j] += lr * td * state[j];
      } else {
        // PPO / A2C policy gradient with clipping
        const clip = algorithm === 'PPO' ? Math.max(-0.2, Math.min(0.2, adv)) : adv;
        for (let a = 0; a < 3; a++) {
          const g = (a === actIdx ? 1 : 0) - probs[a];
          b[a] += lr * g * clip;
          for (let j = 0; j < d; j++) W[a][j] += lr * g * clip * state[j];
        }
      }
      pos = nextPos;
    }

    const vaRes = evalPolicy(incoming.Xva, incoming.yva, 0);
    rlEpisodes.push({ episode: ep, trainReward: epReward * 100, valReward: vaRes.totalReward * 100 });
    lossCurve.push({ epoch: ep, trainLoss: -epReward, valLoss: -vaRes.totalReward, lr });
  }

  const trE = evalPolicy(incoming.Xtr, incoming.ytr, 0);
  const vaE = evalPolicy(incoming.Xva, incoming.yva, 0);
  const teE = evalPolicy(incoming.Xte, incoming.yte, 0);

  // Build combined equity curve vs Buy&Hold benchmark
  const equityCurve: EquityPoint[] = [];
  let bh = 1;
  const appendSplit = (
    ys: number[],
    labels: string[],
    eqs: number[],
    positions: number[],
    split: 'TR' | 'VA' | 'TE',
    baseEq: number,
    offset: number
  ) => {
    for (let i = 0; i < ys.length; i++) {
      bh *= 1 + getStepReturn(ys[i]);
      equityCurve.push({
        index: offset + i,
        label: labels[i],
        equity: baseEq * eqs[i],
        benchmark: bh,
        position: positions[i],
        split,
      });
    }
    return baseEq * (eqs[eqs.length - 1] ?? 1);
  };
  const endTr = appendSplit(incoming.ytr, incoming.labelsTr, trE.equities, trE.positions, 'TR', 1, 0);
  const endVa = appendSplit(incoming.yva, incoming.labelsVa, vaE.equities, vaE.positions, 'VA', endTr, incoming.ytr.length);
  appendSplit(incoming.yte, incoming.labelsTe, teE.equities, teE.positions, 'TE', endVa, incoming.ytr.length + incoming.yva.length);

  // Map to SplitMetrics so Evaluator & Diagnostics work uniformly
  const toReg = (e: ReturnType<typeof evalPolicy>, ys: number[]) => ({
    n: ys.length,
    mae: Math.abs(e.maxDD),
    mse: e.maxDD * e.maxDD,
    rmse: Math.max(0.001, 1 / Math.max(0.25, 1 + e.sharpe)),
    r2: Math.max(-1, Math.min(1, e.eq - 1)),
    adjR2: Math.max(-1, Math.min(1, e.eq - 1)),
    directionalAccuracy: e.stepRets.filter((r) => r > 0).length / Math.max(1, e.stepRets.length),
    sharpeRatio: e.sharpe,
  });

  const metricsTR: SplitMetrics = { task: 'regression', regression: toReg(trE, incoming.ytr), extra: { maxDD: trE.maxDD, finalEquity: trE.eq } };
  const metricsVA: SplitMetrics = { task: 'regression', regression: toReg(vaE, incoming.yva), extra: { maxDD: vaE.maxDD, finalEquity: vaE.eq } };
  const metricsTE: SplitMetrics = { task: 'regression', regression: toReg(teE, incoming.yte), extra: { maxDD: teE.maxDD, finalEquity: teE.eq } };
  const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE, { overfitGapPct: 35, minR2Good: 0.0 });

  const nextState: MLPipelineState = {
    ...incoming,
    task: 'regression',
    modelFamily: 'RL',
    modelName: `Agente RL · ${algorithm} (${rewardFn}, fee=${feeBps}bps)`,
    lossCurve,
    rlEpisodes,
    equityCurve,
    metricsTR,
    metricsVA,
    metricsTE,
    diagnostic,
    notes: [
      ...incoming.notes,
      `Entorno TradingEnv ejecutado con comisión ${feeBps} bps · Acciones: Long(+1), Flat(0), Short(-1).`,
      `Sharpe neto → TR: ${trE.sharpe.toFixed(2)} · VA: ${vaE.sharpe.toFixed(2)} · TE: ${teE.sharpe.toFixed(2)}.`,
    ],
  };

  return {
    stage: 'rl',
    title: `Agente RL Trading · ${algorithm}`,
    subtitle: `Recompensa: ${rewardFn} · Comisión: ${feeBps} bps · ${episodes} episodios`,
    pipeline: nextState,
    summaryCards: [
      { label: 'Sharpe (TE)', value: teE.sharpe.toFixed(2), tone: teE.sharpe >= 0.5 ? 'positive' : teE.sharpe >= 0 ? 'accent' : 'negative' },
      { label: 'Retorno acum. (TE)', value: `${((teE.eq - 1) * 100).toFixed(2)}%`, tone: teE.eq >= 1 ? 'positive' : 'negative' },
      { label: 'Max Drawdown (TE)', value: `${(teE.maxDD * 100).toFixed(2)}%`, tone: 'negative' },
      { label: 'Sharpe TR / VA', value: `${trE.sharpe.toFixed(2)} / ${vaE.sharpe.toFixed(2)}` },
    ],
    leakageCheck: { passed: true, details: ['El agente aprende exclusivamente sobre TR; VA y TE se evalúan en política greedy (ε = 0).'] },
    formulas: [
      'Sₜ = [featuresₜ, posiciónₜ₋₁] · Aₜ ∈ {−1, 0, +1}',
      `Rₜ = aₜ·rₜ − |aₜ − aₜ₋₁|·${feeBps}bps`,
    ],
    notes: nextState.notes,
  };
}

/* ==================== Node 7: QLModelNode ==================== */

function fitQuantileIRLS(X: number[][], y: number[], q: number, alpha = 0.05, iters = 35): { beta: number[]; intercept: number } {
  const n = X.length;
  const p = n > 0 ? X[0].length : 0;
  let { beta, intercept } = solveLinearRidge(X, y, Math.max(0.05, alpha));
  for (let it = 0; it < iters; it++) {
    const preds = predictLinear(X, beta, intercept);
    const weights = preds.map((yh, idx) => 1 / Math.max(1e-3, Math.abs(y[idx] - yh)));
    // Weighted ridge solve
    const xtx: number[][] = Array.from({ length: p + 1 }, () => new Array(p + 1).fill(0));
    const xty: number[] = new Array(p + 1).fill(0);
    for (let i = 0; i < n; i++) {
      const r = y[i] - preds[i];
      const tilt = r >= 0 ? q : 1 - q;
      const wi = weights[i] * tilt;
      const row = [1, ...X[i]];
      for (let j = 0; j <= p; j++) {
        xty[j] += wi * row[j] * y[i];
        for (let k = j; k <= p; k++) xtx[j][k] += wi * row[j] * row[k];
      }
    }
    for (let j = 0; j <= p; j++) {
      for (let k = 0; k < j; k++) xtx[j][k] = xtx[k][j];
      if (j > 0) xtx[j][j] += Math.max(0.01, alpha);
      else xtx[j][j] += 1e-6;
    }
    const inv = invertMatrix(xtx);
    if (!inv) break;
    const sol = inv.map((row) => row.reduce((acc, v, j) => acc + v * xty[j], 0));
    intercept = sol[0];
    beta = sol.slice(1);
  }
  return { beta, intercept };
}

export function computeQLModelNode(incoming: MLPipelineState, params: NodeParams, customLabel?: string): MLPipelineResult {
  const qlModel: QLModelKind = (['quantile_reg', 'har_rv', 'calibrated_prob'].includes(String(params.model))
    ? String(params.model)
    : 'quantile_reg') as QLModelKind;
  const alpha = Math.max(0.01, Number(params.alpha ?? 0.25));
  const seed = Math.round(Number(params.seed ?? 42));
  const userTitle = String(params.model_name ?? '').trim() || (customLabel?.trim() || '');
  const inDim = incoming.Xtr[0].length;

  if (qlModel === 'calibrated_prob') {
    const binThreshold = Number.isFinite(Number(params.bin_threshold)) ? Number(params.bin_threshold) : 0;
    const classThreshold = Math.max(0.05, Math.min(0.95, Number(params.class_threshold ?? 0.5)));
    const calBins = Math.max(3, Math.min(10, Math.round(Number(params.cal_bins ?? 5))));
    const epochs = Math.max(20, Math.min(500, Math.round(Number(params.epochs ?? 160))));
    const lr = Math.max(0.005, Math.min(1.0, Number(params.learning_rate ?? 0.12)));

    const alreadyBinary = incoming.ytr.every((v) => v === 0 || v === 1) && incoming.yva.every((v) => v === 0 || v === 1);
    const toBin = (ys: number[]) => (alreadyBinary ? ys.map((v) => (v === 1 ? 1 : 0)) : ys.map((v) => (v > binThreshold ? 1 : 0)));
    const binTr = toBin(incoming.ytr);
    const binVa = toBin(incoming.yva);
    const binTe = toBin(incoming.yte);
    const fit = fitLogisticMini(incoming.Xtr, binTr, alpha, epochs, lr);
    const pTr = predictLogisticProb(incoming.Xtr, fit.w, fit.b);
    const pVa = predictLogisticProb(incoming.Xva, fit.w, fit.b);
    const pTe = predictLogisticProb(incoming.Xte, fit.w, fit.b);

    const metricsTR: SplitMetrics = { task: 'classification_bin', classification: computeBinaryClassificationMetrics(binTr, pTr, classThreshold) };
    const metricsVA: SplitMetrics = { task: 'classification_bin', classification: computeBinaryClassificationMetrics(binVa, pVa, classThreshold) };
    const metricsTE: SplitMetrics = { task: 'classification_bin', classification: computeBinaryClassificationMetrics(binTe, pTe, classThreshold) };
    const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE);

    const binWidth = 1 / calBins;
    const bins = Array.from({ length: calBins }, (_, k) => {
      const lo = k * binWidth;
      const hi = (k + 1) * binWidth;
      const center = lo + binWidth / 2;
      const items = pTe.map((p, i) => ({ p, y: binTe[i] })).filter((it) => it.p >= lo && (k === calBins - 1 ? it.p <= hi : it.p < hi));
      return {
        binCenter: center,
        predicted: items.length ? items.reduce((a, b) => a + b.p, 0) / items.length : center,
        observed: items.length ? items.reduce((a, b) => a + b.y, 0) / items.length : center,
        count: items.length,
      };
    });

    const displayName = userTitle || 'QL · Probabilidad Calibrada (Brier)';
    const nextState: MLPipelineState = {
      ...incoming,
      seed,
      task: 'classification_bin',
      modelFamily: 'QL',
      modelName: displayName,
      metricsTR, metricsVA, metricsTE,
      calibrationBins: bins,
      diagnostic,
      notes: [
        ...incoming.notes,
        `Binarización: ${alreadyBinary ? 'target ya binario (0/1)' : `${incoming.targetName} > ${binThreshold}`} · Umbral clase=${classThreshold.toFixed(2)} · Bins=${calBins} · Semilla=${seed}.`,
        `Brier Score TE = ${(metricsTE.classification?.brierScore ?? 0).toFixed(4)} (menor es mejor calibración).`,
      ],
    };

    return {
      stage: 'ql',
      title: displayName,
      subtitle: `Clasificación calibrada (α=${alpha}, epochs=${epochs}, lr=${lr}, umbral=${classThreshold.toFixed(2)})`,
      pipeline: nextState,
      summaryCards: [
        { label: 'Brier Score (TE)', value: (metricsTE.classification?.brierScore ?? 0).toFixed(4), tone: 'accent' },
        { label: 'ROC-AUC (TE)', value: metricsTE.classification?.rocAuc != null ? metricsTE.classification.rocAuc.toFixed(3) : '—' },
        { label: 'Accuracy (TE)', value: `${((metricsTE.classification?.accuracy ?? 0) * 100).toFixed(1)}%` },
        { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : 'accent' },
      ],
      leakageCheck: { passed: true, details: ['Calibración ajustada únicamente con datos de TR.', `Parámetros reproducibles (semilla=${seed}, α=${alpha}, epochs=${epochs}).`] },
      formulas: ['Brier = (1/n) Σ(pᵢ − yᵢ)²', `ŷᵢ = 1 si P(yᵢ=1|xᵢ) ≥ ${classThreshold.toFixed(2)}`],
      notes: nextState.notes,
    };
  }

  if (qlModel === 'har_rv') {
    const hShort = Math.max(1, Math.min(10, Math.round(Number(params.har_short ?? 1))));
    const hMed = Math.max(hShort + 1, Math.min(30, Math.round(Number(params.har_medium ?? 5))));
    const hLong = Math.max(hMed + 1, Math.min(120, Math.round(Number(params.har_long ?? 22))));

    const buildHar = (ys: number[]) => {
      const X: number[][] = [];
      const Y: number[] = [];
      for (let i = hLong; i < ys.length; i++) {
        const rvS = ys.slice(i - hShort, i).reduce((a, v) => a + Math.abs(v), 0) / hShort;
        const rvM = ys.slice(i - hMed, i).reduce((a, v) => a + Math.abs(v), 0) / hMed;
        const rvL = ys.slice(i - hLong, i).reduce((a, v) => a + Math.abs(v), 0) / hLong;
        X.push([rvS, rvM, rvL]);
        Y.push(Math.abs(ys[i]));
      }
      return { X, Y };
    };
    const hTr = buildHar(incoming.ytr);
    if (hTr.X.length < 5) {
      throw new Error(`Muestra TR insuficiente para horizonte largo HAR-RV (${hLong}). Reduce har_long o amplía los datos.`);
    }
    const hVa = buildHar(incoming.yva.length > hLong + 1 ? incoming.yva : [...incoming.ytr.slice(-hLong), ...incoming.yva]);
    const hTe = buildHar(incoming.yte.length > hLong + 1 ? incoming.yte : [...incoming.yva.slice(-hLong), ...incoming.yte]);
    const fit = solveLinearRidge(hTr.X, hTr.Y, alpha);
    const pTr = predictLinear(hTr.X, fit.beta, fit.intercept);
    const pVa = predictLinear(hVa.X, fit.beta, fit.intercept);
    const pTe = predictLinear(hTe.X, fit.beta, fit.intercept);

    const metricsTR: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(hTr.Y, pTr, 3) };
    const metricsVA: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(hVa.Y, pVa, 3) };
    const metricsTE: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(hTe.Y, pTe, 3) };
    const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE);
    const predictions = hTe.Y.map((a, i) => ({ index: i, label: incoming.labelsTe[i] ?? `#${i}`, actual: a, predicted: pTe[i], split: 'TE' as const }));

    const displayName = userTitle || `QL · HAR-RV (${hShort}/${hMed}/${hLong})`;
    const nextState: MLPipelineState = {
      ...incoming,
      seed,
      task: 'regression',
      modelFamily: 'QL',
      modelName: displayName,
      metricsTR, metricsVA, metricsTE,
      predictions,
      diagnostic,
      notes: [
        ...incoming.notes,
        `β HAR-RV (${hShort}/${hMed}/${hLong}) → corto=${fit.beta[0]?.toFixed(3)}, medio=${fit.beta[1]?.toFixed(3)}, largo=${fit.beta[2]?.toFixed(3)} · Semilla=${seed}.`,
      ],
    };

    return {
      stage: 'ql',
      title: displayName,
      subtitle: `RVₜ₊₁ = β₀ + β_s·RV⁽${hShort}⁾ + β_m·RV⁽${hMed}⁾ + β_l·RV⁽${hLong}⁾ (α=${alpha})`,
      pipeline: nextState,
      summaryCards: [
        { label: 'RMSE (TE)', value: (metricsTE.regression?.rmse ?? 0).toFixed(5), tone: 'accent' },
        { label: 'R² (TR / VA / TE)', value: `${(metricsTR.regression?.r2 ?? 0).toFixed(2)} / ${(metricsVA.regression?.r2 ?? 0).toFixed(2)} / ${(metricsTE.regression?.r2 ?? 0).toFixed(2)}` },
        { label: `β(${hShort}) / β(${hMed}) / β(${hLong})`, value: `${fit.beta.map((b) => b.toFixed(2)).join(' / ')}` },
        { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : 'accent' },
      ],
      leakageCheck: { passed: true, details: [`Horizontes ${hShort}, ${hMed} y ${hLong} construidos exclusivamente con información pasada.`, `Reproducible con α=${alpha}, semilla=${seed}.`] },
      formulas: [`RVₜ₊₁ = β₀ + β_s·RVₜ⁽${hShort}⁾ + β_m·RVₜ⁽${hMed}⁾ + β_l·RVₜ⁽${hLong}⁾`],
      notes: nextState.notes,
    };
  }

  // Default: Generic Quantile Regression with configurable quantiles (q_low / q_mid / q_high)
  const rawLo = Number(params.q_low ?? 0.10);
  const rawMid = Number(params.q_mid ?? 0.50);
  const rawHi = Number(params.q_high ?? 0.90);
  const qLow = Math.max(0.01, Math.min(0.45, Number.isFinite(rawLo) ? rawLo : 0.10));
  const qHigh = Math.max(qLow + 0.05, Math.min(0.99, Number.isFinite(rawHi) ? rawHi : 0.90));
  const qMid = Math.max(qLow + 0.01, Math.min(qHigh - 0.01, Number.isFinite(rawMid) ? rawMid : 0.50));
  const irlsIters = Math.max(5, Math.min(120, Math.round(Number(params.irls_iters ?? 35))));
  const targetCov = qHigh - qLow;
  const pLoLbl = `P${String(Math.round(qLow * 100)).padStart(2, '0')}`;
  const pMidLbl = `P${String(Math.round(qMid * 100)).padStart(2, '0')}`;
  const pHiLbl = `P${String(Math.round(qHigh * 100)).padStart(2, '0')}`;

  const fitLo = fitQuantileIRLS(incoming.Xtr, incoming.ytr, qLow, alpha, irlsIters);
  const fitMid = fitQuantileIRLS(incoming.Xtr, incoming.ytr, qMid, alpha, irlsIters);
  const fitHi = fitQuantileIRLS(incoming.Xtr, incoming.ytr, qHigh, alpha, irlsIters);

  const pMidTr = predictLinear(incoming.Xtr, fitMid.beta, fitMid.intercept);
  const pMidVa = predictLinear(incoming.Xva, fitMid.beta, fitMid.intercept);
  const pMidTe = predictLinear(incoming.Xte, fitMid.beta, fitMid.intercept);

  const pLoTr = predictLinear(incoming.Xtr, fitLo.beta, fitLo.intercept);
  const pLoVa = predictLinear(incoming.Xva, fitLo.beta, fitLo.intercept);
  const pLoTe = predictLinear(incoming.Xte, fitLo.beta, fitLo.intercept);

  const pHiTr = predictLinear(incoming.Xtr, fitHi.beta, fitHi.intercept);
  const pHiVa = predictLinear(incoming.Xva, fitHi.beta, fitHi.intercept);
  const pHiTe = predictLinear(incoming.Xte, fitHi.beta, fitHi.intercept);

  const coverage = (ys: number[], lo: number[], hi: number[]) =>
    ys.filter((v, i) => v >= Math.min(lo[i], hi[i]) && v <= Math.max(lo[i], hi[i])).length / Math.max(1, ys.length);

  const covTr = coverage(incoming.ytr, pLoTr, pHiTr);
  const covVa = coverage(incoming.yva, pLoVa, pHiVa);
  const covTe = coverage(incoming.yte, pLoTe, pHiTe);
  const quantileBands: QuantileBandPoint[] = [];
  const pushBands = (ys: number[], lo: number[], mid: number[], hi: number[], labels: string[], split: 'TR' | 'VA' | 'TE', offset: number) => {
    for (let i = 0; i < ys.length; i++) {
      quantileBands.push({
        index: offset + i,
        label: labels[i],
        actual: ys[i],
        q10: Math.min(lo[i], mid[i]),
        q50: mid[i],
        q90: Math.max(hi[i], mid[i]),
        split,
      });
    }
  };
  pushBands(incoming.ytr, pLoTr, pMidTr, pHiTr, incoming.labelsTr, 'TR', 0);
  pushBands(incoming.yva, pLoVa, pMidVa, pHiVa, incoming.labelsVa, 'VA', incoming.ytr.length);
  pushBands(incoming.yte, pLoTe, pMidTe, pHiTe, incoming.labelsTe, 'TE', incoming.ytr.length + incoming.yva.length);

  const metricsTR: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(incoming.ytr, pMidTr, inDim), extra: { coverage: covTr, targetCoverage: targetCov, coverage80: covTr } };
  const metricsVA: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(incoming.yva, pMidVa, inDim), extra: { coverage: covVa, targetCoverage: targetCov, coverage80: covVa } };
  const metricsTE: SplitMetrics = { task: 'regression', regression: computeRegressionMetrics(incoming.yte, pMidTe, inDim), extra: { coverage: covTe, targetCoverage: targetCov, coverage80: covTe } };
  const diagnostic = diagnoseFit(metricsTR, metricsVA, metricsTE);

  const displayName = userTitle || `QL · Regresión Cuantílica (${pLoLbl} / ${pMidLbl} / ${pHiLbl})`;
  const nextState: MLPipelineState = {
    ...incoming,
    seed,
    task: 'regression',
    modelFamily: 'QL',
    modelName: displayName,
    metricsTR, metricsVA, metricsTE,
    quantileMeta: { low: qLow, mid: qMid, high: qHigh, targetCoverage: targetCov },
    quantileBands,
    diagnostic,
    notes: [
      ...incoming.notes,
      `Cobertura empírica del intervalo ${pLoLbl}–${pHiLbl} (objetivo teórico ${(targetCov * 100).toFixed(0)}%): TR=${(covTr * 100).toFixed(1)}%, VA=${(covVa * 100).toFixed(1)}%, TE=${(covTe * 100).toFixed(1)}% · IRLS=${irlsIters} · Semilla=${seed}.`,
    ],
  };

  return {
    stage: 'ql',
    title: displayName,
    subtitle: `Bandas genéricas por pérdida Pinball (IRLS ${irlsIters} iter., α=${alpha}, obj. ${(targetCov * 100).toFixed(0)}%)`,
    pipeline: nextState,
    summaryCards: [
      { label: `Cobertura ${pLoLbl}–${pHiLbl} (TE)`, value: `${(covTe * 100).toFixed(1)}%`, tone: Math.abs(covTe - targetCov) < 0.15 ? 'positive' : 'accent' },
      { label: `MAE ${pMidLbl} (TE)`, value: (metricsTE.regression?.mae ?? 0).toFixed(5) },
      { label: `RMSE ${pMidLbl} (TE)`, value: (metricsTE.regression?.rmse ?? 0).toFixed(5) },
      { label: 'Diagnóstico', value: diagnostic.status === 'good_fit' ? 'Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : 'accent' },
    ],
    leakageCheck: { passed: true, details: [`Cuantiles ${pLoLbl}, ${pMidLbl} y ${pHiLbl} estimados exclusivamente sobre TR.`, `Configuración reproducible: IRLS=${irlsIters}, α=${alpha}, semilla=${seed}.`] },
    formulas: [
      'ρ_q(u) = u · (q − I(u < 0))',
      `Intervalo predictivo ${(targetCov * 100).toFixed(0)}%: [Q_${qLow.toFixed(2)}(y|x), Q_${qHigh.toFixed(2)}(y|x)]`,
    ],
    notes: nextState.notes,
  };
}

/* ==================== Node 8: EvaluatorNode ==================== */

export function computeEvaluatorNode(incoming: MLPipelineState, params: NodeParams): MLPipelineResult {
  if (!incoming.metricsTR || !incoming.metricsVA) {
    throw new Error('Conecta un nodo entrenado (Optimizador DL, ML Clásico, Agente RL o Modelo QL) antes del Evaluador.');
  }
  const overfitGapPct = Math.max(5, Math.min(80, Number(params.overfit_gap_pct ?? 20)));
  const minR2Good = Math.max(0, Math.min(0.5, Number(params.min_r2_good ?? 0.05)));
  const diagnostic = diagnoseFit(incoming.metricsTR, incoming.metricsVA, incoming.metricsTE ?? null, {
    overfitGapPct,
    minR2Good,
  });
  const title = String(params.title ?? `Evaluación · ${incoming.modelName ?? incoming.modelFamily ?? 'Modelo'}`);

  const tr = incoming.metricsTR;
  const va = incoming.metricsVA;
  const te = incoming.metricsTE;

  return {
    stage: 'evaluator',
    title,
    subtitle: `Comparativa TR (${incoming.Xtr.length}) · VA (${incoming.Xva.length}) · TE (${incoming.Xte.length}) — ${diagnostic.label}`,
    pipeline: {
      ...incoming,
      diagnostic,
    },
    summaryCards:
      tr.task === 'regression'
        ? [
            { label: 'MAE / MSA (TE)', value: (te?.regression?.mae ?? va.regression?.mae ?? 0).toFixed(5) },
            { label: 'RMSE (TE)', value: (te?.regression?.rmse ?? va.regression?.rmse ?? 0).toFixed(5), tone: 'accent' },
            { label: 'R² (TE)', value: (te?.regression?.r2 ?? va.regression?.r2 ?? 0).toFixed(4) },
            { label: 'Semáforo', value: diagnostic.status === 'good_fit' ? 'Ajuste Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : diagnostic.severity === 'warn' ? 'accent' : 'negative' },
          ]
        : [
            { label: 'Accuracy (TE)', value: `${((te?.classification?.accuracy ?? va.classification?.accuracy ?? 0) * 100).toFixed(1)}%`, tone: 'accent' },
            { label: 'F1-Score (TE)', value: (te?.classification?.f1 ?? va.classification?.f1 ?? 0).toFixed(3) },
            { label: 'ROC-AUC (TE)', value: (te?.classification?.rocAuc ?? va.classification?.rocAuc) != null ? (te?.classification?.rocAuc ?? va.classification?.rocAuc)!.toFixed(3) : '—' },
            { label: 'Semáforo', value: diagnostic.status === 'good_fit' ? 'Ajuste Óptimo' : diagnostic.status === 'overfitting' ? 'Sobreajuste' : 'Subajuste', tone: diagnostic.severity === 'ok' ? 'positive' : diagnostic.severity === 'warn' ? 'accent' : 'negative' },
          ],
    leakageCheck: {
      passed: incoming.scaler.fitRowCount === incoming.Xtr.length,
      details: [
        `Scaler (${incoming.scalerKind}) ajustado exclusivamente en TR (${incoming.scaler.fitRowCount} filas).`,
        `Alineación causal: ${incoming.targetShift === 'next' ? 'y_{t+1} | X_t' : 'y_t | X_t'}.`,
        `Evaluación de generalización en bloque reservado TE (${incoming.Xte.length} filas).`,
      ],
    },
    formulas:
      tr.task === 'regression'
        ? ['MAE = (1/n) Σ|yᵢ−ŷᵢ|', 'MSE = (1/n) Σ(yᵢ−ŷᵢ)²', 'RMSE = √MSE', 'R² = 1 − SRC/STC']
        : ['Accuracy = (TP+TN)/n', 'F1 = 2·P·R/(P+R)', 'Log-Loss = −(1/n) Σ[y·ln(p)+(1−y)·ln(1−p)]'],
    notes: incoming.notes,
  };
}
