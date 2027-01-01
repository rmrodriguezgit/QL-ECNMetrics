import { createRng, randNormal } from './stats';
import { CoefficientRow, Dataset, NodeParams, RegressionResult } from './types';

export type NNActivation = 'relu' | 'tanh' | 'sigmoid' | 'linear' | 'none';
export type NNLayerKind = 'densa' | 'dropout' | 'batchnorm';
export type NNOptimizer = 'adam' | 'adamw' | 'rmsprop' | 'sgd';
export type NNTask = 'regresion' | 'clasificacion';

export interface NNLayerSpec {
  kind: 'input' | 'densa' | 'dropout' | 'batchnorm' | 'output';
  name: string;
  operation: string;
  inDim: number | null;
  outDim: number;
  activation: NNActivation;
  units?: number;
  rate?: number;
  params: number;
}

export interface NNNetworkSpec {
  features: string[];
  standardize: boolean;
  inputDim: number;
  layers: NNLayerSpec[];
  hiddenCount: number;
  totalParams: number;
  complete: boolean;
  task?: NNTask;
  yCol?: string;
}

export interface NNArchitectureResult {
  stage: 'input' | 'layer' | 'output';
  network: NNNetworkSpec;
  summary: string;
  verdict: string;
}

export interface NNDenseWeights {
  kind: 'densa' | 'output';
  inDim: number;
  outDim: number;
  activation: NNActivation;
  W: number[]; // row-major [outDim * inDim]
  b: number[]; // [outDim]
}

export interface NNDropoutWeights {
  kind: 'dropout';
  rate: number;
  dim: number;
}

export interface NNBatchNormWeights {
  kind: 'batchnorm';
  dim: number;
  gamma: number[];
  beta: number[];
  runningMean: number[];
  runningVar: number[];
}

export type NNLayerWeights = NNDenseWeights | NNDropoutWeights | NNBatchNormWeights;

export interface NNTrainedWeights {
  features: string[];
  yCol: string;
  task: NNTask;
  standardize: boolean;
  mean: number[];
  std: number[];
  layers: NNLayerWeights[];
}

export interface NNTrainResult {
  architecture: NNNetworkSpec;
  optimizer: NNOptimizer;
  batchSize: number;
  maxEpochs: number;
  epochsRun: number;
  bestEpoch: number;
  learningRate: number;
  l1: number;
  l2: number;
  patience: number;
  validationRatio: number;
  seed: number;
  nFit: number;
  nVal: number;
  valLoss: number;
  trainR2: number;
  valR2: number;
  trainRMSE: number;
  valRMSE: number;
  trainAcc?: number;
  valAcc?: number;
  trainLossHistory: number[];
  valLossHistory: number[];
  trainAccHistory?: number[];
  valAccHistory?: number[];
  weights: NNTrainedWeights;
  diagnostic: {
    r2Gap: number;
    overfitOk: boolean;
    predictiveOk: boolean;
  };
  verdict: string;
}

export interface EvalPoint {
  actual: number;
  predicted: number;
  residual: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface EvalResult {
  modelLabel: string;
  modelKind: string;
  yCol: string;
  n: number;
  rmse: number;
  mae: number;
  r2Oos: number;
  isClassification?: boolean;
  accuracy?: number;
  brierScore?: number;
  logLoss?: number;
  confusionMatrix?: ConfusionMatrix;
  paramCount?: number;
  trainLossHistory?: number[];
  valLossHistory?: number[];
  bestEpoch?: number;
  epochsRun?: number;
  coefficients?: CoefficientRow[];
  points: EvalPoint[];
  summary: string;
}

const MAX_HIDDEN_LAYERS = 12;
const GRAD_CLIP_NORM = 5.0;
const EPS = 1e-8;

function parseList(raw: unknown): string[] {
  return String(raw ?? '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

function isTruthyStandardize(raw: unknown): boolean {
  const s = String(raw ?? 'si').trim().toLowerCase();
  return s !== 'no' && s !== 'false' && s !== '0';
}

function normalizeActivation(raw: unknown): NNActivation {
  const s = String(raw ?? 'relu').trim().toLowerCase();
  if (s === 'tanh') return 'tanh';
  if (s === 'sigmoid' || s === 'sigmoide') return 'sigmoid';
  if (s === 'linear' || s === 'lineal') return 'linear';
  return 'relu';
}

function normalizeLayerKind(raw: unknown): NNLayerKind {
  const s = String(raw ?? 'densa').trim().toLowerCase();
  if (s === 'dropout') return 'dropout';
  if (s === 'batchnorm' || s === 'batch_norm' || s === 'normalizacion') return 'batchnorm';
  return 'densa';
}

function normalizeOptimizer(raw: unknown): NNOptimizer {
  const s = String(raw ?? 'adam').trim().toLowerCase();
  if (s === 'adamw') return 'adamw';
  if (s === 'rmsprop') return 'rmsprop';
  if (s === 'sgd') return 'sgd';
  return 'adam';
}

function normalizeTask(raw: unknown): NNTask {
  const s = String(raw ?? 'regresion').trim().toLowerCase();
  if (s === 'clasificacion' || s === 'classification' || s === 'binaria') return 'clasificacion';
  return 'regresion';
}

function sigmoid(x: number): number {
  if (x >= 30) return 1;
  if (x <= -30) return 0;
  return 1 / (1 + Math.exp(-x));
}

function applyAct(z: number, act: NNActivation): number {
  switch (act) {
    case 'relu':
      return z > 0 ? z : 0;
    case 'tanh':
      return Math.tanh(z);
    case 'sigmoid':
      return sigmoid(z);
    case 'linear':
    case 'none':
    default:
      return z;
  }
}

function applyActDeriv(z: number, a: number, act: NNActivation): number {
  switch (act) {
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'tanh':
      return 1 - a * a;
    case 'sigmoid':
      return a * (1 - a);
    case 'linear':
    case 'none':
    default:
      return 1;
  }
}

export function buildNNInput(params: NodeParams): NNArchitectureResult {
  const features = Array.from(new Set(parseList(params.features)));
  if (features.length === 0) {
    throw new Error('Define al menos una variable de entrada en "features" (ej. x).');
  }
  const standardize = isTruthyStandardize(params.standardize);
  const inputDim = features.length;
  const network: NNNetworkSpec = {
    features,
    standardize,
    inputDim,
    layers: [
      {
        kind: 'input',
        name: 'Entrada',
        operation: `${inputDim} ${standardize ? 'variables estandarizadas' : 'variables sin escalar'}`,
        inDim: null,
        outDim: inputDim,
        activation: 'none',
        params: 0,
      },
    ],
    hiddenCount: 0,
    totalParams: 0,
    complete: false,
  };
  return {
    stage: 'input',
    network,
    summary: `Capa de entrada con ${inputDim} variable${inputDim === 1 ? '' : 's'}.`,
    verdict: `Capa de entrada con ${inputDim} variables. Añade capas intermedias y cierra con una capa de salida.`,
  };
}

export function appendNNLayer(prev: NNNetworkSpec, params: NodeParams): NNArchitectureResult {
  if (prev.complete) {
    throw new Error('La red ya tiene una capa de salida. Conecta esta capa antes de "Capa de salida".');
  }
  if (prev.hiddenCount >= MAX_HIDDEN_LAYERS) {
    throw new Error(`Se alcanzó el máximo de ${MAX_HIDDEN_LAYERS} capas intermedias.`);
  }
  const last = prev.layers[prev.layers.length - 1];
  const inDim = last.outDim;
  const kind = normalizeLayerKind(params.layer_type);
  const hiddenIdx = prev.hiddenCount + 1;

  let layer: NNLayerSpec;
  let verdict: string;
  if (kind === 'dropout') {
    const rate = Math.max(0.01, Math.min(0.9, Number(params.rate ?? 0.2)));
    layer = {
      kind: 'dropout',
      name: `Oculta ${hiddenIdx}`,
      operation: `Dropout ${rate.toFixed(2)}`,
      inDim,
      outDim: inDim,
      activation: 'none',
      rate,
      params: 0,
    };
    verdict = `Dropout: apaga al azar ${Math.round(rate * 100)}% de las neuronas en cada paso de entrenamiento (no al predecir).`;
  } else if (kind === 'batchnorm') {
    const paramCount = 2 * inDim;
    layer = {
      kind: 'batchnorm',
      name: `Oculta ${hiddenIdx}`,
      operation: 'BatchNorm (γ, β)',
      inDim,
      outDim: inDim,
      activation: 'none',
      params: paramCount,
    };
    verdict = `Normalización por lotes sobre ${inDim} canales (${paramCount} parámetros aprendibles γ y β).`;
  } else {
    const units = Math.max(1, Math.min(256, Math.round(Number(params.units ?? 16))));
    const activation = normalizeActivation(params.activation);
    const paramCount = inDim * units + units;
    layer = {
      kind: 'densa',
      name: `Oculta ${hiddenIdx}`,
      operation: 'Densa',
      inDim,
      outDim: units,
      activation,
      units,
      params: paramCount,
    };
    verdict = `Capa densa de ${units} neuronas con activación ${activation}.`;
  }

  const layers = [...prev.layers, layer];
  const totalParams = prev.totalParams + layer.params;
  const network: NNNetworkSpec = {
    ...prev,
    layers,
    hiddenCount: hiddenIdx,
    totalParams,
    complete: false,
  };
  return {
    stage: 'layer',
    network,
    summary: verdict,
    verdict,
  };
}

export function closeNNOutput(prev: NNNetworkSpec, params: NodeParams): NNArchitectureResult {
  if (prev.complete) {
    throw new Error('Esta red ya fue cerrada con una capa de salida.');
  }
  const yCol = String(params.y ?? '').trim();
  if (!yCol) {
    throw new Error('Especifica la variable respuesta (y) en la capa de salida.');
  }
  const task = normalizeTask(params.task);
  const last = prev.layers[prev.layers.length - 1];
  const inDim = last.outDim;
  const activation: NNActivation = task === 'clasificacion' ? 'sigmoid' : 'linear';
  const paramCount = inDim * 1 + 1;

  const layer: NNLayerSpec = {
    kind: 'output',
    name: 'Salida',
    operation: `Densa → ${yCol}`,
    inDim,
    outDim: 1,
    activation,
    units: 1,
    params: paramCount,
  };

  const network: NNNetworkSpec = {
    ...prev,
    layers: [...prev.layers, layer],
    totalParams: prev.totalParams + paramCount,
    complete: true,
    task,
    yCol,
  };
  return {
    stage: 'output',
    network,
    summary: 'Red lista para entrenar: cumple.',
    verdict:
      task === 'clasificacion'
        ? `Capa de salida para ${yCol}: neurona sigmoide y entropía cruzada binaria. Conecta la red y una tabla al entrenador.`
        : `Capa de salida para ${yCol}: una neurona lineal y error cuadrático medio. Conecta la red y una tabla al entrenador.`,
  };
}

function cloneWeights(layers: NNLayerWeights[]): NNLayerWeights[] {
  return layers.map((l) => {
    if (l.kind === 'dropout') return { ...l };
    if (l.kind === 'batchnorm') {
      return {
        ...l,
        gamma: l.gamma.slice(),
        beta: l.beta.slice(),
        runningMean: l.runningMean.slice(),
        runningVar: l.runningVar.slice(),
      };
    }
    return { ...l, W: l.W.slice(), b: l.b.slice() };
  });
}

function extractRows(ds: Dataset, features: string[], yCol: string): { X: number[][]; y: number[] } {
  const X: number[][] = [];
  const y: number[] = [];
  for (const row of ds.rows) {
    const yv = Number(row[yCol]);
    if (!Number.isFinite(yv)) continue;
    const xRow: number[] = [];
    let ok = true;
    for (const f of features) {
      const xv = Number(row[f]);
      if (!Number.isFinite(xv)) {
        ok = false;
        break;
      }
      xRow.push(xv);
    }
    if (!ok) continue;
    X.push(xRow);
    y.push(yv);
  }
  return { X, y };
}

function computeRMSEAndR2(yTrue: number[], yPred: number[]): { rmse: number; mae: number; r2: number } {
  const n = yTrue.length;
  if (n === 0) return { rmse: NaN, mae: NaN, r2: NaN };
  let sumSq = 0;
  let sumAbs = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) meanY += yTrue[i];
  meanY /= n;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const e = yTrue[i] - yPred[i];
    sumSq += e * e;
    sumAbs += Math.abs(e);
    const dy = yTrue[i] - meanY;
    sst += dy * dy;
  }
  const mse = sumSq / n;
  return {
    rmse: Math.sqrt(mse),
    mae: sumAbs / n,
    r2: sst > EPS ? 1 - sumSq / sst : 0,
  };
}

function forwardSingle(
  x: number[],
  layers: NNLayerWeights[],
  training: boolean,
  rng?: () => number
): { out: number; preActs: number[][]; acts: number[][]; masks: (number[] | null)[]; bnCache: ({ norm: number[]; invStd: number[] } | null)[] } {
  let cur = x.slice();
  const preActs: number[][] = [];
  const acts: number[][] = [cur];
  const masks: (number[] | null)[] = [];
  const bnCache: ({ norm: number[]; invStd: number[] } | null)[] = [];

  for (const l of layers) {
    if (l.kind === 'dropout') {
      if (training && rng && l.rate > 0) {
        const keep = 1 - l.rate;
        const mask = new Array<number>(cur.length);
        const next = new Array<number>(cur.length);
        for (let i = 0; i < cur.length; i++) {
          const m = rng() < keep ? 1 / keep : 0;
          mask[i] = m;
          next[i] = cur[i] * m;
        }
        masks.push(mask);
        preActs.push(next);
        acts.push(next);
        bnCache.push(null);
        cur = next;
      } else {
        masks.push(null);
        preActs.push(cur);
        acts.push(cur);
        bnCache.push(null);
      }
    } else if (l.kind === 'batchnorm') {
      const norm = new Array<number>(l.dim);
      const invStd = new Array<number>(l.dim);
      const next = new Array<number>(l.dim);
      for (let i = 0; i < l.dim; i++) {
        const sInv = 1 / Math.sqrt(Math.max(EPS, l.runningVar[i]));
        const xn = (cur[i] - l.runningMean[i]) * sInv;
        norm[i] = xn;
        invStd[i] = sInv;
        next[i] = l.gamma[i] * xn + l.beta[i];
      }
      masks.push(null);
      bnCache.push({ norm, invStd });
      preActs.push(next);
      acts.push(next);
      cur = next;
    } else {
      const z = new Array<number>(l.outDim);
      const a = new Array<number>(l.outDim);
      for (let o = 0; o < l.outDim; o++) {
        let sum = l.b[o];
        const rowOff = o * l.inDim;
        for (let j = 0; j < l.inDim; j++) {
          sum += l.W[rowOff + j] * cur[j];
        }
        z[o] = sum;
        a[o] = applyAct(sum, l.activation);
      }
      masks.push(null);
      bnCache.push(null);
      preActs.push(z);
      acts.push(a);
      cur = a;
    }
  }
  return { out: cur[0], preActs, acts, masks, bnCache };
}

function standardizeRow(x: number[], mean: number[], std: number[], doStd: boolean): number[] {
  if (!doStd) return x.slice();
  return x.map((v, j) => (v - mean[j]) / std[j]);
}

export function predictWithNN(weights: NNTrainedWeights, ds: Dataset): { indices: number[]; predictions: number[]; actuals: number[] } {
  const indices: number[] = [];
  const predictions: number[] = [];
  const actuals: number[] = [];
  for (let i = 0; i < ds.rows.length; i++) {
    const row = ds.rows[i];
    const yv = Number(row[weights.yCol]);
    if (!Number.isFinite(yv)) continue;
    const xRaw: number[] = [];
    let ok = true;
    for (const f of weights.features) {
      const xv = Number(row[f]);
      if (!Number.isFinite(xv)) {
        ok = false;
        break;
      }
      xRaw.push(xv);
    }
    if (!ok) continue;
    const x = standardizeRow(xRaw, weights.mean, weights.std, weights.standardize);
    const { out } = forwardSingle(x, weights.layers, false);
    indices.push(i);
    predictions.push(out);
    actuals.push(yv);
  }
  return { indices, predictions, actuals };
}

export function trainNNNetwork(spec: NNNetworkSpec, ds: Dataset, params: NodeParams): NNTrainResult {
  if (!spec.complete || !spec.yCol || !spec.task) {
    throw new Error('La red debe cerrarse con una "Capa de salida" antes de entrenar.');
  }
  const missingCols = [...spec.features, spec.yCol].filter((c) => !ds.numericColumns.includes(c));
  if (missingCols.length > 0) {
    throw new Error(`Faltan columnas numéricas en la tabla conectada: ${missingCols.join(', ')}.`);
  }

  const { X: XRaw, y: yAll } = extractRows(ds, spec.features, spec.yCol);
  if (XRaw.length < 15) {
    throw new Error(`Se necesitan al menos 15 filas válidas para entrenar (encontradas: ${XRaw.length}).`);
  }

  const optimizer = normalizeOptimizer(params.optimizer);
  const batchSize = Math.max(4, Math.min(512, Math.round(Number(params.batch_size ?? 32))));
  const maxEpochs = Math.max(10, Math.min(1000, Math.round(Number(params.epochs ?? 400))));
  const learningRate = Math.max(1e-5, Math.min(0.5, Number(params.learning_rate ?? 0.01)));
  const l2 = Math.max(0, Number(params.l2 ?? 0.0001));
  const l1 = Math.max(0, Number(params.l1 ?? 0));
  const patience = Math.max(5, Math.min(200, Math.round(Number(params.patience ?? 30))));
  const validationRatio = Math.max(0.05, Math.min(0.45, Number(params.validation ?? 0.2)));
  const seed = Math.round(Number(params.seed ?? 42));
  const rng = createRng(seed);

  // Split: final validationRatio fraction for validation (matches PDF)
  const nVal = Math.max(5, Math.round(XRaw.length * validationRatio));
  const nFit = XRaw.length - nVal;
  if (nFit < 10) {
    throw new Error('Muy pocas filas para el bloque de ajuste tras reservar validación.');
  }

  const XFitRaw = XRaw.slice(0, nFit);
  const yFit = yAll.slice(0, nFit);
  const XValRaw = XRaw.slice(nFit);
  const yVal = yAll.slice(nFit);

  // Compute standardization ONLY on fit block (anti-leakage!)
  const d = spec.inputDim;
  const mean = new Array<number>(d).fill(0);
  const std = new Array<number>(d).fill(1);
  for (let i = 0; i < nFit; i++) {
    for (let j = 0; j < d; j++) mean[j] += XFitRaw[i][j];
  }
  for (let j = 0; j < d; j++) mean[j] /= nFit;
  for (let i = 0; i < nFit; i++) {
    for (let j = 0; j < d; j++) {
      const diff = XFitRaw[i][j] - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const variance = std[j] > 0 ? (std[j] - 1) / Math.max(1, nFit - 1) : 1;
    std[j] = variance > EPS ? Math.sqrt(variance) : 1;
  }

  const XFit = XFitRaw.map((r) => standardizeRow(r, mean, std, spec.standardize));
  const XVal = XValRaw.map((r) => standardizeRow(r, mean, std, spec.standardize));

  // Initialize layers
  const layers: NNLayerWeights[] = [];
  for (const ls of spec.layers) {
    if (ls.kind === 'input') continue;
    if (ls.kind === 'dropout') {
      layers.push({ kind: 'dropout', rate: ls.rate ?? 0.2, dim: ls.outDim });
    } else if (ls.kind === 'batchnorm') {
      layers.push({
        kind: 'batchnorm',
        dim: ls.outDim,
        gamma: new Array<number>(ls.outDim).fill(1),
        beta: new Array<number>(ls.outDim).fill(0),
        runningMean: new Array<number>(ls.outDim).fill(0),
        runningVar: new Array<number>(ls.outDim).fill(1),
      });
    } else {
      const inDim = ls.inDim ?? 1;
      const outDim = ls.outDim;
      const scale =
        ls.activation === 'relu'
          ? Math.sqrt(2 / inDim)
          : Math.sqrt(2 / (inDim + outDim));
      const W = new Array<number>(outDim * inDim);
      for (let i = 0; i < W.length; i++) W[i] = randNormal(rng) * scale;
      const b = new Array<number>(outDim).fill(0);
      layers.push({ kind: ls.kind === 'output' ? 'output' : 'densa', inDim, outDim, activation: ls.activation, W, b });
    }
  }

  // Optimizer state arrays aligned with layers
  const mW: (number[] | null)[] = layers.map((l) => (l.kind === 'densa' || l.kind === 'output' ? new Array<number>(l.W.length).fill(0) : l.kind === 'batchnorm' ? new Array<number>(l.gamma.length).fill(0) : null));
  const vW: (number[] | null)[] = layers.map((l) => (l.kind === 'densa' || l.kind === 'output' ? new Array<number>(l.W.length).fill(0) : l.kind === 'batchnorm' ? new Array<number>(l.gamma.length).fill(0) : null));
  const mB: (number[] | null)[] = layers.map((l) => (l.kind === 'densa' || l.kind === 'output' ? new Array<number>(l.b.length).fill(0) : l.kind === 'batchnorm' ? new Array<number>(l.beta.length).fill(0) : null));
  const vB: (number[] | null)[] = layers.map((l) => (l.kind === 'densa' || l.kind === 'output' ? new Array<number>(l.b.length).fill(0) : l.kind === 'batchnorm' ? new Array<number>(l.beta.length).fill(0) : null));

  const beta1 = 0.9;
  const beta2 = 0.999;
  const rmsDecay = 0.9;
  let stepCount = 0;

  const evalLoss = (Xs: number[][], ys: number[]): { loss: number; preds: number[]; acc: number } => {
    let total = 0;
    let correct = 0;
    const preds = new Array<number>(Xs.length);
    for (let i = 0; i < Xs.length; i++) {
      const { out } = forwardSingle(Xs[i], layers, false);
      preds[i] = out;
      if (spec.task === 'clasificacion') {
        const p = Math.max(EPS, Math.min(1 - EPS, out));
        total += -(ys[i] * Math.log(p) + (1 - ys[i]) * Math.log(1 - p));
        if ((out >= 0.5 ? 1 : 0) === (ys[i] >= 0.5 ? 1 : 0)) correct += 1;
      } else {
        const e = out - ys[i];
        total += e * e;
      }
    }
    return { loss: total / Xs.length, preds, acc: Xs.length > 0 ? correct / Xs.length : 0 };
  };

  let bestValLoss = Infinity;
  let bestEpoch = 1;
  let bestWeights = cloneWeights(layers);
  let waitCount = 0;
  const trainLossHistory: number[] = [];
  const valLossHistory: number[] = [];
  const trainAccHistory: number[] = [];
  const valAccHistory: number[] = [];

  const order = Array.from({ length: nFit }, (_, i) => i);

  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    // Shuffle training indices deterministically
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let start = 0; start < nFit; start += batchSize) {
      const end = Math.min(nFit, start + batchSize);
      const bLen = end - start;

      // Update BatchNorm running stats on current mini-batch before backprop
      for (let li = 0; li < layers.length; li++) {
        const l = layers[li];
        if (l.kind !== 'batchnorm') continue;
        const bMean = new Array<number>(l.dim).fill(0);
        const bVar = new Array<number>(l.dim).fill(0);
        for (let k = start; k < end; k++) {
          const idx = order[k];
          const partial = forwardSingle(XFit[idx], layers.slice(0, li), false).acts;
          const vec = partial[partial.length - 1];
          for (let j = 0; j < l.dim; j++) bMean[j] += vec[j];
        }
        for (let j = 0; j < l.dim; j++) bMean[j] /= bLen;
        for (let k = start; k < end; k++) {
          const idx = order[k];
          const partial = forwardSingle(XFit[idx], layers.slice(0, li), false).acts;
          const vec = partial[partial.length - 1];
          for (let j = 0; j < l.dim; j++) {
            const diff = vec[j] - bMean[j];
            bVar[j] += diff * diff;
          }
        }
        for (let j = 0; j < l.dim; j++) {
          bVar[j] /= bLen;
          l.runningMean[j] = 0.9 * l.runningMean[j] + 0.1 * bMean[j];
          l.runningVar[j] = 0.9 * l.runningVar[j] + 0.1 * Math.max(EPS, bVar[j]);
        }
      }

      // Accumulate gradients over mini-batch
      const gW: (number[] | null)[] = layers.map((l) =>
        l.kind === 'densa' || l.kind === 'output'
          ? new Array<number>(l.W.length).fill(0)
          : l.kind === 'batchnorm'
            ? new Array<number>(l.gamma.length).fill(0)
            : null
      );
      const gB: (number[] | null)[] = layers.map((l) =>
        l.kind === 'densa' || l.kind === 'output'
          ? new Array<number>(l.b.length).fill(0)
          : l.kind === 'batchnorm'
            ? new Array<number>(l.beta.length).fill(0)
            : null
      );

      for (let k = start; k < end; k++) {
        const idx = order[k];
        const { out, preActs, acts, masks, bnCache } = forwardSingle(XFit[idx], layers, true, rng);
        const yTrue = yFit[idx];

        // Output layer loss derivative dL/da_L
        // MSE: d((a-y)^2)/da = 2*(a-y); BCE+sigmoid combined: dL/dz = a - y
        let delta: number[];
        if (spec.task === 'clasificacion') {
          delta = [out - yTrue];
        } else {
          delta = [2 * (out - yTrue)];
        }

        for (let li = layers.length - 1; li >= 0; li--) {
          const l = layers[li];
          if (l.kind === 'dropout') {
            const mask = masks[li];
            if (mask) {
              for (let j = 0; j < delta.length; j++) delta[j] *= mask[j];
            }
          } else if (l.kind === 'batchnorm') {
            const bc = bnCache[li];
            const gg = gW[li]!;
            const gb = gB[li]!;
            const nextDelta = new Array<number>(l.dim);
            for (let j = 0; j < l.dim; j++) {
              gg[j] += delta[j] * (bc ? bc.norm[j] : 0);
              gb[j] += delta[j];
              nextDelta[j] = delta[j] * l.gamma[j] * (bc ? bc.invStd[j] : 1);
            }
            delta = nextDelta;
          } else {
            const gw = gW[li]!;
            const gb = gB[li]!;
            const aIn = acts[li];
            const zOut = preActs[li];
            const aOut = acts[li + 1];
            const dz = new Array<number>(l.outDim);
            for (let o = 0; o < l.outDim; o++) {
              if (spec.task === 'clasificacion' && l.kind === 'output') {
                dz[o] = delta[o];
              } else {
                dz[o] = delta[o] * applyActDeriv(zOut[o], aOut[o], l.activation);
              }
              gb[o] += dz[o];
              const rowOff = o * l.inDim;
              for (let j = 0; j < l.inDim; j++) {
                gw[rowOff + j] += dz[o] * aIn[j];
              }
            }
            if (li > 0) {
              const prevDelta = new Array<number>(l.inDim).fill(0);
              for (let o = 0; o < l.outDim; o++) {
                const rowOff = o * l.inDim;
                const dzo = dz[o];
                for (let j = 0; j < l.inDim; j++) {
                  prevDelta[j] += l.W[rowOff + j] * dzo;
                }
              }
              delta = prevDelta;
            }
          }
        }
      }

      // Average gradients, add L1/L2 penalties (coupled unless adamw), compute global norm for clipping
      let normSq = 0;
      for (let li = 0; li < layers.length; li++) {
        const l = layers[li];
        const gw = gW[li];
        const gb = gB[li];
        if (!gw || !gb) continue;
        for (let i = 0; i < gw.length; i++) {
          let g = gw[i] / bLen;
          if ((l.kind === 'densa' || l.kind === 'output') && optimizer !== 'adamw') {
            if (l2 > 0) g += 2 * l2 * l.W[i];
            if (l1 > 0) g += l1 * (l.W[i] >= 0 ? 1 : -1);
          }
          gw[i] = g;
          normSq += g * g;
        }
        for (let i = 0; i < gb.length; i++) {
          const g = gb[i] / bLen;
          gb[i] = g;
          normSq += g * g;
        }
      }
      const gNorm = Math.sqrt(normSq);
      const clipScale = gNorm > GRAD_CLIP_NORM ? GRAD_CLIP_NORM / gNorm : 1;

      stepCount += 1;
      const bc1 = 1 - Math.pow(beta1, stepCount);
      const bc2 = 1 - Math.pow(beta2, stepCount);

      const updateArr = (
        arr: number[],
        grad: number[],
        m: number[],
        v: number[],
        applyDecoupledDecay: boolean
      ) => {
        for (let i = 0; i < arr.length; i++) {
          const g = grad[i] * clipScale;
          if (optimizer === 'adam' || optimizer === 'adamw') {
            m[i] = beta1 * m[i] + (1 - beta1) * g;
            v[i] = beta2 * v[i] + (1 - beta2) * g * g;
            const mHat = m[i] / bc1;
            const vHat = v[i] / bc2;
            if (applyDecoupledDecay && optimizer === 'adamw' && l2 > 0) {
              arr[i] *= 1 - learningRate * l2;
            }
            arr[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + EPS);
          } else if (optimizer === 'rmsprop') {
            v[i] = rmsDecay * v[i] + (1 - rmsDecay) * g * g;
            arr[i] -= (learningRate * g) / (Math.sqrt(v[i]) + EPS);
          } else {
            arr[i] -= learningRate * g;
          }
        }
      };

      for (let li = 0; li < layers.length; li++) {
        const l = layers[li];
        const gw = gW[li];
        const gb = gB[li];
        if (!gw || !gb) continue;
        if (l.kind === 'batchnorm') {
          updateArr(l.gamma, gw, mW[li]!, vW[li]!, false);
          updateArr(l.beta, gb, mB[li]!, vB[li]!, false);
        } else if (l.kind === 'densa' || l.kind === 'output') {
          updateArr(l.W, gw, mW[li]!, vW[li]!, true);
          updateArr(l.b, gb, mB[li]!, vB[li]!, false);
        }
      }
    }

    const { loss: trLoss, acc: trAcc } = evalLoss(XFit, yFit);
    const { loss: vaLoss, acc: vaAcc } = evalLoss(XVal, yVal);
    trainLossHistory.push(trLoss);
    valLossHistory.push(vaLoss);
    if (spec.task === 'clasificacion') {
      trainAccHistory.push(trAcc);
      valAccHistory.push(vaAcc);
    }

    if (vaLoss < bestValLoss - 1e-7) {
      bestValLoss = vaLoss;
      bestEpoch = epoch;
      bestWeights = cloneWeights(layers);
      waitCount = 0;
    } else {
      waitCount += 1;
      if (waitCount >= patience) break;
    }
  }

  // Restore best epoch weights
  for (let i = 0; i < layers.length; i++) layers[i] = bestWeights[i];
  const fitEval = evalLoss(XFit, yFit);
  const valEval = evalLoss(XVal, yVal);
  const fitStats = computeRMSEAndR2(yFit, fitEval.preds);
  const valStats = computeRMSEAndR2(yVal, valEval.preds);
  const r2Gap = fitStats.r2 - valStats.r2;
  const overfitOk = r2Gap <= 0.1;
  const predictiveOk = valStats.r2 > 0;

  const epochsRun = trainLossHistory.length;
  const weights: NNTrainedWeights = {
    features: spec.features,
    yCol: spec.yCol,
    task: spec.task,
    standardize: spec.standardize,
    mean,
    std,
    layers: bestWeights,
  };

  return {
    architecture: spec,
    optimizer,
    batchSize,
    maxEpochs,
    epochsRun,
    bestEpoch,
    learningRate,
    l1,
    l2,
    patience,
    validationRatio,
    seed,
    nFit,
    nVal,
    valLoss: valEval.loss,
    trainR2: fitStats.r2,
    valR2: valStats.r2,
    trainRMSE: fitStats.rmse,
    valRMSE: valStats.rmse,
    ...(spec.task === 'clasificacion'
      ? {
          trainAcc: fitEval.acc,
          valAcc: valEval.acc,
          trainAccHistory,
          valAccHistory,
        }
      : {}),
    trainLossHistory,
    valLossHistory,
    weights,
    diagnostic: {
      r2Gap,
      overfitOk,
      predictiveOk,
    },
    verdict:
      spec.task === 'clasificacion'
        ? `Red multicapa de clasificación entrenada con ${optimizer} (${epochsRun} épocas, parada temprana con paciencia ${patience}). Mejor época: ${bestEpoch} · Exactitud val. = ${(valEval.acc * 100).toFixed(1)}% · Entropía cruzada val. = ${valEval.loss.toFixed(4)}.`
        : `Red multicapa entrenada con ${optimizer} (${epochsRun} épocas, parada temprana con paciencia ${patience}). Se conservan los pesos de la mejor época (${bestEpoch}) de validación.`,
  };
}

function predictLinearRegression(model: RegressionResult, ds: Dataset): { actuals: number[]; predictions: number[] } {
  const actuals: number[] = [];
  const predictions: number[] = [];
  const interceptRow = model.coefficients.find((c) => c.term === 'const' || c.term === 'Intercepto');
  const intercept = interceptRow ? interceptRow.estimate : 0;
  const slopeRows = model.coefficients.filter((c) => c.term !== 'const' && c.term !== 'Intercepto');

  for (const row of ds.rows) {
    const yv = Number(row[model.yCol]);
    if (!Number.isFinite(yv)) continue;
    let eta = intercept;
    let ok = true;
    for (const coef of slopeRows) {
      const xv = Number(row[coef.term]);
      if (!Number.isFinite(xv)) {
        ok = false;
        break;
      }
      eta += coef.estimate * xv;
    }
    if (!ok) continue;
    const pred = model.kind === 'logit' ? sigmoid(eta) : eta;
    actuals.push(yv);
    predictions.push(pred);
  }
  return { actuals, predictions };
}

export function evaluateModelOnDataset(
  input: { nn?: NNTrainedWeights; nnResult?: NNTrainResult; reg?: RegressionResult; label: string },
  ds: Dataset
): EvalResult {
  let actuals: number[];
  let predictions: number[];
  let yCol: string;
  let modelKind: string;
  let isClassification = false;
  let paramCount: number | undefined;

  if (input.nn) {
    const res = predictWithNN(input.nn, ds);
    actuals = res.actuals;
    predictions = res.predictions;
    yCol = input.nn.yCol;
    isClassification = input.nn.task === 'clasificacion';
    modelKind = `Red multicapa (${input.nn.task})`;
    paramCount =
      input.nnResult?.architecture.totalParams ??
      input.nn.layers.reduce((acc, l) => {
        if (l.kind === 'densa' || l.kind === 'output') return acc + l.W.length + l.b.length;
        if (l.kind === 'batchnorm') return acc + l.gamma.length + l.beta.length;
        return acc;
      }, 0);
  } else if (input.reg) {
    const res = predictLinearRegression(input.reg, ds);
    actuals = res.actuals;
    predictions = res.predictions;
    yCol = input.reg.yCol;
    isClassification = input.reg.kind === 'logit';
    modelKind = input.reg.kind.toUpperCase();
    paramCount = input.reg.coefficients.length;
  } else {
    throw new Error('Conecta un modelo entrenado (red neuronal o regresión) al puerto "model".');
  }

  if (actuals.length === 0) {
    throw new Error(`No hay filas completas con "${yCol}" y sus predictores en la tabla de evaluación.`);
  }

  const { rmse, mae, r2 } = computeRMSEAndR2(actuals, predictions);
  const points: EvalPoint[] = actuals.map((actual, i) => ({
    actual,
    predicted: predictions[i],
    residual: actual - predictions[i],
  }));

  if (isClassification) {
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    let logLossSum = 0;
    for (let i = 0; i < actuals.length; i++) {
      const yTrue = actuals[i] >= 0.5 ? 1 : 0;
      const pRaw = Math.max(0, Math.min(1, predictions[i]));
      const pClip = Math.max(EPS, Math.min(1 - EPS, pRaw));
      const yHat = pRaw >= 0.5 ? 1 : 0;
      if (yTrue === 1 && yHat === 1) tp += 1;
      else if (yTrue === 0 && yHat === 1) fp += 1;
      else if (yTrue === 0 && yHat === 0) tn += 1;
      else fn += 1;
      logLossSum += -(yTrue * Math.log(pClip) + (1 - yTrue) * Math.log(1 - pClip));
    }
    const accuracy = (tp + tn) / actuals.length;
    const brierScore = rmse * rmse;
    const logLoss = logLossSum / actuals.length;

    return {
      modelLabel: input.label,
      modelKind,
      yCol,
      n: actuals.length,
      rmse,
      mae,
      r2Oos: r2,
      isClassification: true,
      accuracy,
      brierScore,
      logLoss,
      confusionMatrix: { tp, fp, tn, fn },
      paramCount,
      ...(input.nnResult
        ? {
            trainLossHistory: input.nnResult.trainLossHistory,
            valLossHistory: input.nnResult.valLossHistory,
            bestEpoch: input.nnResult.bestEpoch,
            epochsRun: input.nnResult.epochsRun,
          }
        : {}),
      ...(input.reg ? { coefficients: input.reg.coefficients } : {}),
      points,
      summary: `Evaluación de clasificación (${actuals.length} obs.): Exactitud = ${(accuracy * 100).toFixed(1)}%, RMSE (√Brier) = ${rmse.toFixed(5)}, Brier = ${brierScore.toFixed(5)}, Log-Loss = ${logLoss.toFixed(5)}${paramCount !== undefined ? ` · ${paramCount} parámetros` : ''}.`,
    };
  }

  return {
    modelLabel: input.label,
    modelKind,
    yCol,
    n: actuals.length,
    rmse,
    mae,
    r2Oos: r2,
    paramCount,
    ...(input.nnResult
      ? {
          trainLossHistory: input.nnResult.trainLossHistory,
          valLossHistory: input.nnResult.valLossHistory,
          bestEpoch: input.nnResult.bestEpoch,
          epochsRun: input.nnResult.epochsRun,
        }
      : {}),
    ...(input.reg ? { coefficients: input.reg.coefficients } : {}),
    points,
    summary: `Evaluación sobre la tabla conectada (${actuals.length} obs.), sin volver a ajustar el modelo: RMSE = ${rmse.toFixed(6)}, MAE = ${mae.toFixed(6)}, R² fuera de muestra = ${r2.toFixed(4)}.`,
  };
}
